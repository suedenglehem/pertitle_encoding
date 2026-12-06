#!/usr/bin/env python3
"""Compare baseline vs optimized encodes: bitrate + VMAF distributions + per-GOP."""
import json
import subprocess
import sys

FP = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffprobe_g"
import os
os.environ["LD_LIBRARY_PATH"] = ":".join(
    f"/dd2/andrei/ffmpeg-docker/ffmpeg-src/{d}"
    for d in ["libavutil", "libavcodec", "libavformat", "libavfilter",
              "libswscale", "libswresample"])


def stats(path):
    out = subprocess.check_output(
        [FP, "-v", "quiet", "-show_entries", "format=size,duration",
         "-of", "csv=p=0", path], text=True).strip().split(",")
    vals = [float(x) for x in out]
    size = max(vals)
    dur = min(vals)
    return {"kbps": round(size * 8 / dur / 1000, 1), "kb": round(size * 8 / 1000)}


def pctl(xs, p):
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[i]


def vmaf_stats(path, gop_len):
    d = json.load(open(path))
    scores = [(f["metrics"]["vmaf"]["score"]
               if isinstance(f["metrics"]["vmaf"], dict)
               else f["metrics"]["vmaf"])
              for f in d["frames"]]
    s = {
        "mean": round(sum(scores) / len(scores), 2),
        "p05": round(pctl(scores, 0.05), 2),
        "p01": round(pctl(scores, 0.01), 2),
        "min": round(min(scores), 2),
    }
    per_gop = []
    for g in range(0, len(scores), gop_len):
        blk = scores[g:g + gop_len]
        per_gop.append(round(sum(blk) / len(blk), 1))
    s["per_gop"] = per_gop
    return s


def main():
    base, opt, src = sys.argv[1], sys.argv[2], sys.argv[3]
    vb, vo = sys.argv[4], sys.argv[5]
    gop = int(sys.argv[6])

    sb, so = stats(base), stats(opt)
    vb, vo = vmaf_stats(vb, gop), vmaf_stats(vo, gop)
    dkbps = so["kbps"] - sb["kbps"]
    dv = so["mean"] - vb["mean"] if False else vo["mean"] - vb["mean"]

    print(f"{'metric':<12} {'baseline(2pass)':>16} {'optimizer(1pass)':>17} {'delta':>10}")
    print(f"{'kbps':<12} {sb['kbps']:>16} {so['kbps']:>17} {dkbps:>+10}")
    print(f"{'VMAF mean':<12} {vb['mean']:>16} {vo['mean']:>17} {vo['mean']-vb['mean']:>+10.2f}")
    print(f"{'VMAF p05':<12} {vb['p05']:>16} {vo['p05']:>17} {vo['p05']-vb['p05']:>+10.2f}")
    print(f"{'VMAF p01':<12} {vb['p01']:>16} {vo['p01']:>17} {vo['p01']-vb['p01']:>+10.2f}")
    print(f"{'VMAF min':<12} {vb['min']:>16} {vo['min']:>17} {vo['min']-vb['min']:>+10.2f}")
    print("\nper-GOP mean VMAF (baseline):", vb["per_gop"])
    print("per-GOP mean VMAF (optimizer):", vo["per_gop"])
    wins = sum(1 for a, b in zip(vo["per_gop"], vb["per_gop"]) if a > b)
    print(f"GOPs where optimizer beats baseline: {wins}/{len(vb['per_gop'])}")


if __name__ == "__main__":
    main()
