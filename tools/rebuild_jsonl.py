#!/usr/bin/env python3
"""Rebuild dataset jsonl from existing work dir (enc_crf*.mp4, vmaf_crf*.json)
with current features.json — reuse labels, refresh features after feature changes.

Usage: rebuild_jsonl.py WORKDIR --tag NAME [--gop 48] [--preset medium]
"""
import argparse
import json
import os
import subprocess

FP = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffprobe_g"
LD = ":".join(f"/dd2/andrei/ffmpeg-docker/ffmpeg-src/{d}"
              for d in ["libavutil", "libavcodec", "libavformat",
                        "libavfilter", "libswscale", "libswresample"])


def packet_bits_per_gop(path, gop_len):
    out = subprocess.check_output([FP, "-v", "quiet", "-select_streams", "v:0",
                                   "-show_entries", "packet=pts,size",
                                   "-of", "csv=p=0", path], text=True,
                                  env=dict(os.environ, LD_LIBRARY_PATH=LD))
    rows = [l.split(",") for l in out.strip().splitlines() if l.strip()]
    rows.sort(key=lambda r: float(r[0]))
    gops = {}
    for i, (_, s) in enumerate(rows):
        gops.setdefault(i // gop_len, []).append(int(s))
    return {g: sum(v) for g, v in gops.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gop", type=int, default=48)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--outdir", default="/dd2/andrei/pertitle/dataset")
    a = ap.parse_args()

    feats = json.load(open(f"{a.workdir}/features.json"))
    fmap = {g["gop"]: g for g in feats["gops"]}
    import re
    crfs = sorted(int(m.group(1)) for f in os.listdir(a.workdir)
                  if (m := re.fullmatch(r"enc_crf(\d+)\.mp4", f)))

    rows = []
    for crf in crfs:
        enc = f"{a.workdir}/enc_crf{crf}.mp4"
        d = json.load(open(f"{a.workdir}/vmaf_crf{crf}.json"))
        scores = [(f["metrics"]["vmaf"]["score"]
                   if isinstance(f["metrics"]["vmaf"], dict)
                   else f["metrics"]["vmaf"]) for f in d["frames"]]
        bits = packet_bits_per_gop(enc, a.gop)
        for g, gb in bits.items():
            blk = scores[g * a.gop:(g + 1) * a.gop]
            if not blk:
                continue
            blk_s = sorted(blk)
            n = len(blk_s)
            f = fmap.get(g, {})
            rows.append({
                "clip": a.tag, "gop": g, "crf": crf, "preset": a.preset,
                "frames": n,
                "features": {k: f.get(k) for k in
                             ["ydif", "ydif_max", "ydif_p95", "ydif_std",
                              "range", "contrast", "yavg", "satavg",
                              "complexity", "ydif_c", "ydif_ratio"]},
                "labels": {"bits": gb,
                           "vmaf_mean": round(sum(blk) / n, 3),
                           "vmaf_p05": round(blk_s[int(0.05 * (n - 1))], 3),
                           "vmaf_min": round(blk_s[0], 3)},
            })

    out = f"{a.outdir}/{a.tag}.jsonl"
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
