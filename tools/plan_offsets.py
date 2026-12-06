#!/usr/bin/env python3
"""GOP-VMAF v0 controller: per-GOP QP offsets from content features.

Rationale (PRD 11.1, heuristic seed of the learned allocator):
spend bits where marginal VMAF gain per bit is highest. For x264, frame
bits scale ~ 2^(-QP/6) with complexity; VMAF saturates on low-complexity
content. So push QP up (save bits) on easy GOPs and down (spend bits) on
complex GOPs, keeping the average QP shift calibrated to hit the target
bitrate via --beta.

qd_i = clip(alpha * log2(c_med / c_i), -max_delta, +max_delta) + beta

Prints the comma-separated offset list (escaped for -vf) on the last line.
"""
import argparse
import json
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--beta", type=float, default=0.0, help="global QP shift (bitrate calibration)")
    ap.add_argument("--max-delta", type=float, default=8.0)
    ap.add_argument("--mode", choices=["log", "u"], default="log")
    ap.add_argument("--out", default="offsets.json")
    a = ap.parse_args()

    feats = json.load(open(a.features))
    gops = feats["gops"]
    cs = [g["complexity"] for g in gops]
    s = sorted(cs)
    c_med = s[len(s) // 2]

    cs_s = sorted(cs)
    spread = max(max(c - c_med for c in cs), 1e-6)
    spread_neg = max(c_med - min(c for c in cs), 1e-6)
    spread = max(spread, spread_neg)

    offs = []
    for g in gops:
        c = g["complexity"]
        if a.mode == "u":
            # inverted-U: spend bits on median-complexity GOPs, save on extremes
            d = abs(c - c_med) / spread          # 0 at median, 1 at extremes
            qd = a.beta + a.alpha * (2.0 * d - 1.0)
        else:
            qd = a.alpha * math.log2(c_med / max(c, 1e-6)) + a.beta
        qd = max(-a.max_delta, min(a.max_delta, qd))
        qd = max(-51.0, min(51.0, qd))
        offs.append(round(qd, 2))

    json.dump({"alpha": a.alpha, "beta": a.beta, "offsets": offs},
              open(a.out, "w"), indent=1)
    print("offsets per GOP:", offs)
    # filtergraph-escaped list for -vf qp_probe=offsets=...
    print(",".join(str(o) for o in offs).replace(",", "\\,"))


if __name__ == "__main__":
    main()
