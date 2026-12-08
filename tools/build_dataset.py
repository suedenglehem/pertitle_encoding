#!/usr/bin/env python3
"""GOP-VMAF dataset generator (PRD §17): QP-grid encodes + per-GOP labels.

For a source clip: features (signalstats) -> encode at each CRF in the grid
(single pass, preset fixed) -> full-reference VMAF -> per-GOP labels:
bits, vmaf mean/p05/min. Rows carry clip id, gop id, features, crf, labels.

Usage: build_dataset.py CLIP --tag NAME [--crfs 22,24,...] [--gop 48]
Output: dataset/NAME.jsonl
"""
import argparse
import json
import os
import subprocess
import sys

F = "/dd2/andrei/ffmpeg-docker/ffmpeg-src"
FF = f"{F}/ffmpeg_g"
FP = f"{F}/ffprobe_g"
LD = ":".join(f"{F}/{d}" for d in ["libavutil", "libavcodec", "libavformat",
                                   "libavfilter", "libswscale", "libswresample"])
TOOLS = "/dd2/andrei/pertitle/tools"


def env():
    e = dict(os.environ, LD_LIBRARY_PATH=LD)
    return e


def run(cmd, **kw):
    return subprocess.run(cmd, env=env(), stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, check=True, **kw)


def packet_bits_per_gop(path, gop_len):
    out = subprocess.check_output([FP, "-v", "quiet", "-select_streams", "v:0",
                                   "-show_entries", "packet=pts,size",
                                   "-of", "csv=p=0", path], text=True, env=env())
    rows = [l.split(",") for l in out.strip().splitlines() if l.strip()]
    rows.sort(key=lambda r: float(r[0]))
    gops = {}
    for i, (_, s) in enumerate(rows):
        gops.setdefault(i // gop_len, []).append(int(s))
    return {g: sum(v) for g, v in gops.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gop", type=int, default=48)
    ap.add_argument("--crfs", default="22,24,26,28,30,32,34,36,38,40")
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--codec", default="libx264",
                    help="encoder codec (libx264; libx265 for the h265 corpus)")
    ap.add_argument("--outdir", default="/dd2/andrei/pertitle/dataset")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    work = f"{a.outdir}/_{a.tag}"
    os.makedirs(work, exist_ok=True)
    crfs = [int(c) for c in a.crfs.split(",")]

    # features once (content-level, independent of encode setting)
    feats_json = f"{work}/features.json"
    subprocess.check_call([sys.executable, "-I", f"{TOOLS}/extract_features.py",
                           a.clip, str(a.gop), "--out", feats_json,
                           "--stats-log", f"{work}/stats.log"], env=env())
    feats = json.load(open(feats_json))
    fmap = {g["gop"]: g for g in feats["gops"]}
    nframes = feats["frames"]

    rows = []
    for crf in crfs:
        enc = f"{work}/enc_crf{crf}.mp4"
        vmaf = f"{work}/vmaf_crf{crf}.json"
        print(f"[{a.tag}] crf={crf}: encode", flush=True)
        # NVENC has no -crf private option; its constqp knob is -qp.
        crfarg = ["-qp", str(crf)] if "nvenc" in a.codec else ["-crf", str(crf)]
        run([FF, "-y", "-hide_banner", "-loglevel", "warning", "-i", a.clip,
             "-c:v", a.codec, "-preset", a.preset, *crfarg,
             "-an", enc])
        print(f"[{a.tag}] crf={crf}: vmaf", flush=True)
        run([FF, "-y", "-hide_banner", "-loglevel", "warning", "-i", a.clip,
             "-i", enc, "-lavfi", f"[0:v][1:v]libvmaf=log_fmt=json:log_path={vmaf}",
             "-f", "null", "-"])
        bits = packet_bits_per_gop(enc, a.gop)
        d = json.load(open(vmaf))
        scores = [(f["metrics"]["vmaf"]["score"]
                   if isinstance(f["metrics"]["vmaf"], dict)
                   else f["metrics"]["vmaf"]) for f in d["frames"]]
        for g, gb in bits.items():
            blk = scores[g * a.gop:(g + 1) * a.gop]
            if not blk:
                continue
            blk_s = sorted(blk)
            n = len(blk_s)
            f = fmap.get(g, {})
            rows.append({
                "clip": a.tag,
                "gop": g,
                "crf": crf,
                "preset": a.preset,
                "frames": n,
                "features": dict(f),
                "labels": {"bits": gb,
                           "vmaf_mean": round(sum(blk) / n, 3),
                           "vmaf_p05": round(blk_s[int(0.05 * (n - 1))], 3),
                           "vmaf_min": round(blk_s[0], 3)},
            })
        print(f"[{a.tag}] crf={crf}: {len(bits)} GOPs labelled", flush=True)

    out = f"{a.outdir}/{a.tag}.jsonl"
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
