#!/usr/bin/env python3
"""Scene-cut-aware GOP boundary builder (PRD 8.3, acceptance 2).

Detects cuts with ffmpeg's scdet (per-frame luma-difference scene score),
classifies hard cuts vs gradual transitions, logs every cut with its
confidence, and builds GOP boundaries:
  - splits at hard cuts (score >= --hard) so no GOP crosses a hard cut
  - merges segments shorter than --gop-min into a neighbor (anti-strobe:
    flashes/strobe/noisy material must not shatter the GOP structure)
  - caps segments longer than --gop-max by splitting on the fixed grid
  - mode=off -> pure fixed grid; mode=auto -> split at hard cuts only;
    mode=on -> split at every detected cut (score >= --soft)
Outputs bounds.json {bounds, cuts, keyframe_frames, fps, mode, segments}
consumed by extract_features.py --bounds, qp_probe cuts=, -force_key_frames.
"""
import argparse
import json
import os
import re
import subprocess
import sys

F = "/dd2/andrei/ffmpeg-docker/ffmpeg-src"
ENV = dict(os.environ, LD_LIBRARY_PATH=":".join(
    f"{F}/lib{d}" for d in ("avutil", "avcodec", "avformat", "avfilter", "swscale", "swresample")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="bounds.json")
    ap.add_argument("--fps", type=float, default=0.0, help="0 = probe source fps")
    ap.add_argument("--frames", type=int, default=0, help="0 = probe frame count")
    ap.add_argument("--mode", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--gop", type=int, default=48, help="fixed GOP length (grid)")
    ap.add_argument("--gop-min", type=int, default=12, help="min segment length (anti-strobe)")
    ap.add_argument("--gop-max", type=int, default=96, help="max segment length (grid cap)")
    ap.add_argument("--hard", type=float, default=12.0, help="hard-cut score threshold")
    ap.add_argument("--soft", type=float, default=5.0, help="scdet detection threshold")
    a = ap.parse_args()

    ff, fp = f"{F}/ffmpeg_g", f"{F}/ffprobe_g"
    fps = a.fps
    if fps <= 0:
        r = subprocess.check_output([fp, "-v", "quiet", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", a.src],
            text=True, env=ENV).strip()
        num, den = r.split("/")
        fps = float(num) / float(den)
    frames = a.frames
    if frames <= 0:
        r = subprocess.check_output([fp, "-v", "quiet", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames", "-of", "csv=p=0", a.src],
            text=True, env=ENV).strip()
        if not r.isdigit() or int(r) == 0:
            d = float(subprocess.check_output([fp, "-v", "quiet", "-show_entries",
                "format=duration", "-of", "csv=p=0", a.src], text=True, env=ENV).strip())
            frames = int(round(d * fps))
        else:
            frames = int(r)

    cuts = []
    if a.mode != "off":
        out = subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "info", "-i", a.src,
            "-vf", f"scdet=threshold={a.soft}", "-f", "null", "-"],
            capture_output=True, text=True, env=ENV).stderr
        for m in re.finditer(r"lavfi\.scd\.score:\s*([\d.]+),\s*lavfi\.scd\.time:\s*([\d.]+)", out):
            s, t = float(m.group(1)), float(m.group(2))
            f = int(round(t * fps))
            if 0 < f < frames:
                cuts.append({"frame": f, "score": round(s, 3),
                             "kind": "hard" if s >= a.hard else "gradual",
                             "confidence": round(min(1.0, s / 25.0), 3)})
        cuts.sort(key=lambda c: c["frame"])

    # split points: hard cuts (auto) or all detected cuts (on)
    split = [c["frame"] for c in cuts
             if (c["kind"] == "hard") or (a.mode == "on")]
    score_of = {c["frame"]: c["score"] for c in cuts}

    bounds = [0]
    for f in sorted(set(split)):
        bounds.append(f)

    # anti-strobe merge: any non-final segment shorter than gop_min merges into
    # its predecessor (drop its start boundary); repeat until stable.
    while True:
        lens = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)] + \
               [frames - bounds[-1]]
        short = [i for i, L in enumerate(lens[:-1]) if L < a.gop_min]
        if not short:
            break
        # drop the boundary whose cut has the LOWEST confidence (flash, not scene)
        i = min(short, key=lambda j: score_of.get(bounds[j + 1], 0.0))
        bounds.pop(i + 1)

    # grid cap: segments longer than gop_max split on the fixed grid
    caps = []
    for i, b in enumerate(bounds):
        end = bounds[i + 1] if i + 1 < len(bounds) else frames
        n = b
        while end - n > a.gop_max:
            n += a.gop
            caps.append(n)
    bounds = sorted(set(bounds + caps))

    segs = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)] + \
           [frames - bounds[-1]]
    json.dump({"bounds": bounds, "cuts": cuts, "keyframe_frames": bounds[1:],
               "fps": fps, "frames": frames, "mode": a.mode, "segments": segs},
              open(a.out, "w"), indent=1)

    hard = sum(1 for c in cuts if c["kind"] == "hard")
    print(f"scene-cut[{a.mode}]: {len(cuts)} cuts ({hard} hard, {len(cuts)-hard} gradual), "
          f"{len(bounds)-1} GOPs (grid would be {(frames + a.gop - 1)//a.gop}), "
          f"segment lens {segs}")
    for c in cuts:
        print(f"  cut f={c['frame']} score={c['score']} {c['kind']} conf={c['confidence']}")
    print("bounds:", bounds)


if __name__ == "__main__":
    main()
