#!/usr/bin/env python3
"""Media-correctness verifier (PRD 20, acceptance 10).

Compares an encoded output against its source and the encoder's stderr log:
  - decode pass clean (decoder compatibility: zero stderr from a full decode)
  - frame count preserved (packet count, display order)
  - PTS strictly monotone, no duplicate/zero-length packets
  - no frame-dropping gaps (max pts gap <= 1.5/fps; informational for VFR)
  - duration match <= 1.5 frame intervals
  - geometry match: width/height/pix_fmt; fps mismatch = WARNING (interlaced /
    VFR sources legitimately report field rate)
Exit 0 clean, 1 on any hard violation, 2 usage. Prints one human line + JSON.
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
FF, FP = f"{F}/ffmpeg_g", f"{F}/ffprobe_g"


def probe(path, entries, stream=True):
    sel = ["-select_streams", "v:0"] if stream else []
    out = subprocess.check_output(
        [FP, "-v", "quiet", *sel, "-show_entries", entries, "-of", "json", path],
        text=True, env=ENV)
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--enc-log", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    def s0(path):
        d = probe(path, "stream=nb_frames,width,height,pix_fmt,r_frame_rate,duration,avg_frame_rate")
        if not d.get("streams"):
            raise RuntimeError("no video stream")
        return d["streams"][0]

    def dead(msg):
        # unreadable container = hard failure, not a traceback (negative control)
        res = {"out": a.out, "violations": [msg], "warnings": [], "ok": False}
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)
        print(f"FAIL {os.path.basename(a.out)}: {msg}")
        sys.exit(1)

    try:
        s = s0(a.src)
    except Exception as e:
        dead(f"cannot probe source {a.src}: {e}")
    try:
        o = s0(a.out)
    except Exception as e:
        dead(f"cannot probe output {a.out}: {e}")
    viol, warn = [], []

    # 1. decode pass (decoder compatibility)
    dec = subprocess.run([FF, "-v", "error", "-i", a.out, "-f", "null", "-"],
                         capture_output=True, text=True, env=ENV)
    dec_err = dec.stderr.strip()
    if dec_err:
        viol.append(f"decode errors: {dec_err.splitlines()[0][:120]}")

    # 2. frame count (packets in display order)
    def npk(path):
        d = probe(path, "packet=pts_time")
        return d.get("packets", [])
    opk = sorted(float(p["pts_time"]) for p in npk(a.out) if "pts_time" in p)
    nsrc = int(s.get("nb_frames") or 0)
    if nsrc and len(opk) != nsrc:
        viol.append(f"frame count {len(opk)} != source {nsrc}")
    spk = sorted(float(p["pts_time"]) for p in npk(a.src) if "pts_time" in p)
    mg_src = max((b - c for c, b in zip(spk, spk[1:])), default=0.0)
    fps = eval(s["r_frame_rate"].replace("/", "/")) if s.get("r_frame_rate") else 25.0
    fi = 1.0 / fps

    # 3. PTS monotone + duplicates
    if len(opk) > 1:
        diffs = [b - c for c, b in zip(opk, opk[1:])]
        if any(d <= 0 for d in diffs):
            viol.append("PTS not strictly increasing (dup/reorder)")
        # 4. drop gap: only for CFR-ish sources (avg==r_frame_rate); VFR -> warn
        vfr = s.get("avg_frame_rate") != s.get("r_frame_rate")
        mg = max(diffs)
        # source-inherent gaps (VFR, MPEG-TS discontinuity) pass through —
        # acceptance 10 is about NO MATERIAL INCREASE, so compare vs source gap
        if mg > max(1.5 * fi, mg_src + 0.5 * fi):
            (warn if vfr else viol).append(f"max pts gap {mg:.3f}s > {1.5*fi:.3f}s (dropped frames?)")

    # 5. duration
    dsrc = float(s.get("duration") or 0) or (spk[-1] - spk[0] + fi if spk else 0)
    dout = float(o.get("duration") or 0) or (opk[-1] - opk[0] + fi if opk else 0)
    if abs(dout - dsrc) > 1.5 * fi:
        viol.append(f"duration {dout:.3f}s vs source {dsrc:.3f}s")

    # 6. geometry
    for k in ("width", "height", "pix_fmt"):
        if s.get(k) != o.get(k):
            viol.append(f"{k} changed {s.get(k)} -> {o.get(k)}")
    if s.get("r_frame_rate") != o.get("r_frame_rate"):
        warn.append(f"r_frame_rate {s.get('r_frame_rate')} -> {o.get('r_frame_rate')} (interlaced/field-rate?)")

    # 7. encoder log: dropped / discontinuity markers
    log_hits = 0
    if a.enc_log and os.path.exists(a.enc_log):
        txt = open(a.enc_log, errors="replace").read()
        log_hits = len(re.findall(r"dropped|duplicate|non-monoton|corrupt|B-pic|lost", txt, re.I))

    res = {"out": a.out, "frames": len(opk), "decode_errors": bool(dec_err),
           "max_gap_s": round(max(diffs), 4) if len(opk) > 1 else 0.0,
           "max_gap_src_s": round(mg_src, 4),
           "duration_src": round(dsrc, 3), "duration_out": round(dout, 3),
           "log_hits": log_hits, "violations": viol, "warnings": warn,
           "ok": not viol}
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    head = ("OK   " if res["ok"] else "FAIL ") + f"{os.path.basename(a.out)}: " + \
           f"{len(opk)}f gap={res['max_gap_s']}s dur={dout:.2f}/{dsrc:.2f}s"
    print(head + (" viol=" + "; ".join(viol) if viol else ""))
    for w in warn:
        print("  warn:", w)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
