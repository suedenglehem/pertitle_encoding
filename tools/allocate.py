#!/usr/bin/env python3
"""Lagrangian per-GOP QP allocation over learned R-D/VMAF curves.

For each GOP i the model gives predicted bits_i(crf) and vmaf_i(crf).
Pick crf_i maximizing vmaf_i(crf) - lam * bits_i(crf); bisect lam so total
predicted bits hit the target. Output = per-GOP QP offsets (crf_i - base_crf)
for qp_probe, printed escaped on the last line.

Usage: allocate.py features.json --target-kbps 800 --fps 25 [--base-crf 28]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np

import fvec
COLS = fvec.COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--model", default="/dd2/andrei/pertitle/models/model.joblib")
    ap.add_argument("--target-kbps", type=float, required=True)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--base-crf", type=float, default=28.0)
    ap.add_argument("--gop", type=int, default=48)
    ap.add_argument("--max-delta", type=float, default=12.0)
    ap.add_argument("--p05-weight", type=float, default=0.0,
                    help="tail-aware objective: maximize vmaf + w*p05")
    ap.add_argument("--objective", choices=["mean", "log"], default="mean",
                    help="log = sum log(vmaf): relative marginal gain protects tail GOPs")
    ap.add_argument("--bit-scale", type=float, default=1.0,
                    help="multiply predicted bits by this factor (global closed-loop "
                         "calibration: measured/predicted from a prior encode)")
    ap.add_argument("--grid-step", type=float, default=1.0,
                    help="crf grid step; 0.5+ needed at high bitrate where 1 crf ~6%% "
                         "of bits — integer grid quantizes the total-rate hit (surplus "
                         "plateau) and cannot land between grid points")
    ap.add_argument("--grid-floor", type=float, default=22.0,
                    help="crf grid floor for allocation: match the model's training "
                         "grid floor (model flat-extrapolates below it); in-regime "
                         "1080p models train from crf18-20")
    ap.add_argument("--actuator-kappa", type=float, default=1.0,
                    help="actuator slope calibration: applied offsets move bits at "
                         "1/kappa of the model's crf slope, so offsets are emitted as "
                         "(crf_i - base)/kappa. libsvtav1 segment-QP offsets ~7x flatter "
                         "than crf (SVT CRF+AQ absorbs uniform segment offsets); "
                         "x264/x265/NVENC real-QP actuators use kappa=1")
    ap.add_argument("--floor-frac", type=float, default=0.0,
                    help="anti-starvation: per-GOP bits floor = frac * (target/n); "
                         "GOPs picked below the floor are forced up to its lowest-quality "
                         "grid point (structural tail protection, model-independent)")
    ap.add_argument("--out", default="/dd2/andrei/pertitle/phase1/offsets_model.json")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    feats = json.load(open(a.features))
    gops = sorted(feats["gops"], key=lambda g: g["gop"])
    nframes = feats["frames"]

    grid = list(np.arange(a.grid_floor, 52.5, a.grid_step))
    X = np.array([fvec.gop_x(c, g) for g in gops for c in grid], dtype=np.float64)
    pb = bundle["models"]["bits"].predict(X)
    pv = bundle["models"]["vmaf"].predict(X)
    pp = bundle["models"]["p05"].predict(X)
    n, m = len(gops), len(grid)
    # per-GOP frame length: scene-segment length from features (extract_features
    # --bounds), defaulting to the fixed gop; the short final GOP falls out of
    # the measured counts, so bits = per-frame rate * segment length.
    lens = np.array([float(g.get("len", a.gop)) for g in gops])
    bits = np.exp(pb).reshape(n, m) * lens[:, None]  # bits per GOP at each crf
    vmaf = pv.reshape(n, m) + a.p05_weight * pp.reshape(n, m)
    if a.objective == "log":
        vmaf = np.log(np.maximum(vmaf, 1e-3))
    bits *= a.bit_scale

    target_bits = a.target_kbps * 1000.0 / 8.0 * (nframes / a.fps)
    floor = a.floor_frac * target_bits / n if a.floor_frac > 0 else 0.0

    def total(lam):
        s = vmaf - lam * bits
        pick = np.argmax(s, axis=1)
        if floor > 0.0:
            # clamp each GOP's contribution at the anti-starvation floor: a GOP the
            # lambda optimum starves below the floor is forced to the highest crf
            # (cheapest) that still meets it — monotone, bisection stays valid.
            contrib = np.maximum(bits[np.arange(n), pick], floor)
            return contrib.sum(), pick
        return bits[np.arange(n), pick].sum(), pick

    lo, hi = 0.0, 1e-2
    min_bits = total(1e9)[0]
    degenerate = min_bits > target_bits
    if degenerate:
        print(f"WARNING: predicted min bits {min_bits/1000:.0f}kb exceeds target "
              f"{target_bits/1000:.0f}kb — allocation degenerate (bits head "
              f"overpredicts; allocation will be uniform max-crf, offsets UNCLAMPED "
              f"so global-calib can bootstrap from the true floor)", file=sys.stderr)
    while total(hi)[0] > target_bits and hi < 1e6:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        tb, _ = total(mid)
        if tb > target_bits:
            lo = mid
        else:
            hi = mid
    lam = (lo + hi) / 2
    tb, pick = total(lam)

    crfs = [grid[p] for p in pick]
    if degenerate:
        # target unreachable in-model: allow offsets to reach the grid edge (base_crf
        # ±16 → crf 20..52). The loop's per-iter CAP limits motion; GLOBALCAL's scale
        # measured at the true floor (~crf51) is <1 and re-allocation then hits target.
        offs = [(c - a.base_crf) / a.actuator_kappa for c in crfs]
    else:
        offs = [max(-a.max_delta, min(a.max_delta,
                (c - a.base_crf) / a.actuator_kappa)) for c in crfs]
    if a.actuator_kappa != 1.0:
        # actuator quantizes offsets to integer QP deltas (lrint in the adapters):
        # sub-unit offsets vanish. Snap to integers so the applied control is the
        # allocation, not a rounding artifact.
        offs = [float(round(o)) for o in offs]
    else:
        offs = [round(o, 2) for o in offs]
    json.dump({"lam": float(lam), "pred_bits_total": float(tb),
               "target_bits": float(target_bits),
               "crfs": [float(c) for c in crfs], "offsets": [float(o) for o in offs]},
              open(a.out, "w"), indent=1)
    print(f"lam={lam:.3e} pred_bits={tb/1000:.1f}kb target={target_bits/1000:.1f}kb")
    print("crfs:", [round(c, 1) for c in crfs])
    print("offsets:", offs)
    print(",".join(str(o) for o in offs).replace(",", "\\,"))


if __name__ == "__main__":
    main()
