#!/usr/bin/env python3
# Aggregate 4K range-extension cells: kbps vs target + VMAF mean/p05/min.
import json, os, subprocess, sys
R = "/dd2/andrei/pertitle/phase1_4k/range"
FP = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffprobe_g"
def kbps(p):
    d = float(subprocess.check_output([FP, "-v", "quiet", "-show_entries",
        "format=duration", "-of", "csv=p=0", p], text=True).strip())
    return os.path.getsize(p) * 8 / d / 1000
def vm(p):
    fr = json.load(open(p))["frames"]
    v = sorted(f["metrics"]["vmaf"] for f in fr)
    n = len(v)
    return sum(v) / n, v[int(.05 * n)], v[0]
print(f"{'cell':28} {'kbps':>8} {'vs tgt':>7}  {'VMAF mean':>9} {'p05':>6} {'min':>6}")
for codec, arms in (("nvenc", ["plain", "opt"]),
                    ("av1", ["plain", "1p", "opt"]),
                    ("x265", ["plain", "opt"])):
    for tg in (1000, 3000):
        for a in arms:
            m = f"{R}/uhd1_{tg}_{codec}_{a}.mp4"
            j = f"{R}/vmaf_uhd1_{tg}_{codec}_{a}.json"
            try:
                k = kbps(m); om, op5, omn = vm(j)
                print(f"{codec} @{tg} {a:5} {k:8.1f} {100*(k-tg)/tg:+6.1f}%  {om:9.2f} {op5:6.2f} {omn:6.2f}")
            except Exception as e:
                print(f"{codec} @{tg} {a:5}  MISSING ({type(e).__name__})")
