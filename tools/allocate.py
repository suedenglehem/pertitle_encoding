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
GRID = list(np.arange(22.0, 52.5, 1.0))  # match training grid floor: model flat-extrapolates below crf22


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
    ap.add_argument("--out", default="/dd2/andrei/pertitle/phase1/offsets_model.json")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    feats = json.load(open(a.features))
    gops = sorted(feats["gops"], key=lambda g: g["gop"])
    nframes = feats["frames"]

    X = np.array([fvec.gop_x(c, g) for g in gops for c in GRID], dtype=np.float64)
    pb = bundle["models"]["bits"].predict(X)
    pv = bundle["models"]["vmaf"].predict(X)
    pp = bundle["models"]["p05"].predict(X)
    n, m = len(gops), len(GRID)
    bits = np.exp(pb).reshape(n, m) * a.gop          # bits per GOP at each crf
    vmaf = pv.reshape(n, m) + a.p05_weight * pp.reshape(n, m)
    if a.objective == "log":
        vmaf = np.log(np.maximum(vmaf, 1e-3))
    # last GOP may be short
    last = nframes - (n - 1) * a.gop
    if 0 < last < a.gop:
        bits[n - 1] *= last / a.gop
    bits *= a.bit_scale

    target_bits = a.target_kbps * 1000.0 / 8.0 * (nframes / a.fps)

    def total(lam):
        s = vmaf - lam * bits
        pick = np.argmax(s, axis=1)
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

    crfs = [GRID[p] for p in pick]
    if degenerate:
        # target unreachable in-model: allow offsets to reach the grid edge (base_crf
        # ±16 → crf 20..52). The loop's per-iter CAP limits motion; GLOBALCAL's scale
        # measured at the true floor (~crf51) is <1 and re-allocation then hits target.
        offs = [round(c - a.base_crf, 2) for c in crfs]
    else:
        offs = [round(max(-a.max_delta, min(a.max_delta, c - a.base_crf)), 2) for c in crfs]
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
