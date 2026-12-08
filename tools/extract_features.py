#!/usr/bin/env python3
"""Per-GOP content features via FFmpeg signalstats metadata (GOP-VMAF v0).

signalstats in FFmpeg 9.1 always emits full stats metadata (no stat flags);
keys used: YDIF (temporal delta), YMAX-YMIN (luma range), SATAVG.
Aggregated per GOP into a complexity proxy; emitted to features.json for
plan_offsets.py.

Usage: extract_features.py SRC GOP --out features.json
"""
import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict

FF = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffmpeg_g"
LIBDIRS = ["libavutil", "libavcodec", "libavformat", "libavfilter",
           "libswscale", "libswresample"]
ROOT = "/dd2/andrei/ffmpeg-docker/ffmpeg-src"
KEYS = ("YDIF", "YMAX", "YMIN", "SATAVG", "YAVG", "YHIGH", "YLOW")


def run_stats(src, stats_log, scale=1):
    import os
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(f"{ROOT}/{d}" for d in LIBDIRS))
    pre = f"scale=iw/{scale}:ih/{scale}:flags=area," if scale > 1 else ""
    subprocess.run(
        [FF, "-hide_banner", "-y", "-i", src,
         "-vf", f"{pre}signalstats,metadata=mode=print:file={stats_log}",
         "-an", "-f", "null", "-"],
        check=True, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse(stats_log):
    per_frame = {}
    cur = None
    rx_frame = re.compile(r"^frame:(\d+)\s+pts:")
    rx_kv = re.compile(r"lavfi\.signalstats\.([A-Z0-9]+)=([-\d.]+)")
    for line in open(stats_log):
        m = rx_frame.match(line.strip())
        if m:
            cur = int(m.group(1))
            per_frame[cur] = {}
            continue
        m = rx_kv.search(line)
        if m and cur is not None:
            per_frame[cur][m.group(1)] = float(m.group(2))
    return per_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("gop", type=int)
    ap.add_argument("--out", default="features.json")
    ap.add_argument("--stats-log", default="stats.log")
    ap.add_argument("--bounds", default="",
                    help="bounds.json from scene.py: aggregate per variable-length "
                         "scene segment instead of the fixed gop grid")
    a = ap.parse_args()

    if a.bounds:
        import bisect
        bounds = json.load(open(a.bounds))["bounds"]
        def seg_of(i):
            return max(0, bisect.bisect_right(bounds, i) - 1)
    else:
        def seg_of(i):
            return i // a.gop

    run_stats(a.src, a.stats_log)
    per_frame = parse(a.stats_log)
    nframes = len(per_frame)
    # coarse pass: 1/8-scale YDIF = block-level temporal change.
    # ydif_ratio = coarse/fine distinguishes blocky noise (ratio~1, DCT-cheap)
    # from fine-grain noise (ratio~0.2, DCT-expensive) at equal ydif.
    run_stats(a.src, a.stats_log + ".coarse", scale=8)
    coarse = parse(a.stats_log + ".coarse")
    coarse_ydif = defaultdict(float)
    coarse_n = defaultdict(int)
    for i in range(nframes):
        g = seg_of(i)
        coarse_ydif[g] += abs(coarse.get(i, {}).get("YDIF", 0.0))
        coarse_n[g] += 1
    agg = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    for i in range(nframes):
        f = per_frame.get(i, {})
        g = seg_of(i)
        for k in KEYS:
            v = f.get(k, 0.0)
            agg[g][k] += abs(v) if k == "YDIF" else v
        counts[g] += 1

    # per-frame YDIF lists for distribution stats (noise vs motion discriminator)
    ydif_lists = defaultdict(list)
    for i in range(nframes):
        ydif_lists[seg_of(i)].append(abs(per_frame.get(i, {}).get("YDIF", 0.0)))

    def pctl(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]

    gops = []
    for g in sorted(agg):
        n = max(counts[g], 1)
        ydif = agg[g]["YDIF"] / n
        rng = (agg[g]["YMAX"] - agg[g]["YMIN"]) / n
        sat = agg[g]["SATAVG"] / n
        yavg = agg[g]["YAVG"] / n
        contrast = (agg[g]["YHIGH"] - agg[g]["YLOW"]) / n
        yl = ydif_lists[g]
        mean = sum(yl) / max(len(yl), 1)
        ydif_std = (sum((v - mean) ** 2 for v in yl) / max(len(yl), 1)) ** 0.5
        gops.append({
            "gop": g,
            "len": n,
            "ydif": round(ydif, 4),
            "ydif_max": round(max(yl) if yl else 0.0, 4),
            "ydif_p95": round(pctl(yl, 0.95) if yl else 0.0, 4),
            "ydif_std": round(ydif_std, 4),
            "range": round(rng, 4),
            "contrast": round(contrast, 4),
            "yavg": round(yavg, 4),
            "satavg": round(sat, 4),
            "ydif_c": round(coarse_ydif[g] / max(coarse_n[g], 1), 4),
            "ydif_ratio": round(coarse_ydif[g] / max(coarse_n[g], 1) / max(ydif, 1e-6), 4),
            # v0 complexity proxy: temporal change + luma spread + saturation
            "complexity": round(ydif + 0.25 * rng + 2.0 * sat, 4),
        })

    json.dump({"gop_len": a.gop, "frames": nframes, "gops": gops},
              open(a.out, "w"), indent=1)
    cs = [g["complexity"] for g in gops]
    print(f"extracted {nframes} frames -> {len(gops)} GOPs; "
          f"complexity min={min(cs):.1f} max={max(cs):.1f}")


if __name__ == "__main__":
    main()
