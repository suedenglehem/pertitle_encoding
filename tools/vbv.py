#!/usr/bin/env python3
"""VBV state tracking + offset repair for the per-GOP optimizer.

Simulates the encoder leaky-bucket at GOP boundaries:
    B_i = B_{i-1} + target_rate * (gop/fps) - bits_i
with 0 <= B_i <= bufsize. Given per-GOP predicted bits at the allocated
offsets, moves offsets (raise QP to drain an overfilling buffer, lower QP
to save an underflowing one) and returns repaired offsets + the trajectory.
The encoder's own VBV enforces per-frame compliance; this controller shapes
the per-GOP allocation so the encoder never has to fight it (PRD 21.6:
"CBR controller tracks VBV state and respects tested encoder constraints").

Usage (JSON in/out for optimize.sh):
  vbv.py --offsets offsets.json --features feats.json --model m.joblib \
         --base-crf 23 --target-kbps 4000 --bufsize-kbits 2000 [--gop 48 --fps 25] \
         [--kappa 1.0] [--out offsets_vbv.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joblib
import numpy as np
import fvec


def simulate(offsets, crfs, feats, model, base, gop, fps, target_kbps, bufsize_kb, init_full):
    M = model["models"]
    # segment lengths from features (scene-aware variable GOPs); fixed gop default
    lens = [float(g.get("len", gop)) for g in feats]
    bits = [float(max(np.exp(M["bits"].predict(np.array([fvec.gop_x(c, g)]))[0]) * ln, 1.0))
            for c, g, ln in zip(crfs, feats, lens)]
    drain = [target_kbps * 1000.0 / 8.0 * (ln / fps) for ln in lens]
    B = init_full * bufsize_kb * 1000.0
    traj = []
    for i, b in enumerate(bits):
        B = B + drain[i] - b
        traj.append(B / 1000.0)  # kbits
    return bits, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-crf", type=float, required=True)
    ap.add_argument("--target-kbps", type=float, required=True)
    ap.add_argument("--bufsize-kbits", type=float, required=True)
    ap.add_argument("--gop", type=int, default=48)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--init-fullness", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=12)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = joblib.load(a.model)
    feats = json.load(open(a.features))["gops"]
    d = json.load(open(a.offsets))
    offs = list(d["offsets"])
    kappa = a.kappa

    for it in range(a.max_iter):
        crfs = [a.base_crf + o * kappa for o in offs]
        bits, traj = simulate(offs, crfs, feats, model, a.base_crf, a.gop, a.fps,
                              a.target_kbps, a.bufsize_kbits, a.init_fullness)
        viol = [(i, t) for i, t in enumerate(traj) if t > a.bufsize_kbits + 1e-9 or t < -1e-9]
        if not viol:
            break
        for i, t in viol:
            if t > a.bufsize_kbits:      # overfull: GOP produced too few bits vs drain
                offs[i] -= a.step       # -> lower QP, produce more
            else:                        # underflow: GOP produced too many bits
                offs[i] += a.step       # -> raise QP, produce fewer
        if kappa != 1.0:
            offs = [float(round(o)) for o in offs]
    crfs = [a.base_crf + o * kappa for o in offs]
    bits, traj = simulate(offs, crfs, feats, model, a.base_crf, a.gop, a.fps,
                          a.target_kbps, a.bufsize_kbits, a.init_fullness)
    resid = [(i, round(t, 1)) for i, t in enumerate(traj)
             if t > a.bufsize_kbits + 1e-9 or t < -1e-9]
    d["offsets_vbv"] = offs
    d["vbv_trajectory_kbits"] = [round(t, 1) for t in traj]
    d["vbv_bufsize_kbits"] = a.bufsize_kbits
    d["vbv_residual_violations"] = resid
    json.dump(d, open(a.out, "w"), indent=1)
    print(f"vbv: {len(viol) if viol else 0} violations repaired in {it+1} iters; "
          f"residual {len(resid)}; B range [{min(traj):.0f}, {max(traj):.0f}] kbits "
          f"of {a.bufsize_kbits:.0f}")
    if resid:
        print("residual:", resid)


if __name__ == "__main__":
    main()
