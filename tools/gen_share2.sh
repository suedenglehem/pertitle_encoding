#!/usr/bin/env bash
# Second share batch: sh9-sh11 (Dragnet action, Dreamscape sci-fi, Aphrodite period).
# 30s, 25fps, native res, crf8. Share is untrusted: read-only, outputs to phase1.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
S=/mnt/xtra
W=/dd2/andrei/pertitle/phase1
cd "$W"
declare -a SRC=(
  "sh9|2400|video/Dragnet 1987 1080p BluRay HEVC x265 BONE.mkv"
  "sh10|1500|video/Dreamscape 1984 REMASTERED 1080p BluRay HEVC x65 5.1 BONE.mkv"
  "sh11|2400|video/Aphrodite.1982.LCJ.Editions.BDRemux.1080p.mkv"
)
for e in "${SRC[@]}"; do
  IFS='|' read -r tag ss f <<< "$e"
  out=${tag}.mp4
  if [ -f "$out" ] && [ -s "$out" ]; then echo "$out exists"; continue; fi
  $FF -y -hide_banner -loglevel warning -ss "$ss" -t 30 -i "$S/$f" \
      -map 0:v:0 -vf "fps=25,format=yuv420p" \
      -c:v libx264 -preset medium -crf 8 -an "$out" 2>/dev/null
  [ -s "$out" ] && echo "built $out from $f" || echo "FAILED $out from $f"
done
echo SHARE2_NORM_OK
cd /dd2/andrei/pertitle
for c in sh9 sh10 sh11; do
  [ -s dataset/$c.jsonl ] && { echo "$c done"; continue; }
  [ -s phase1/$c.mp4 ] && echo "$c"
done | xargs -P3 -I{} .venv/bin/python -I tools/build_dataset.py \
    phase1/{}.mp4 --tag {} --crfs 18,20,22,24,26,28,30,32,34,36 --gop 48
echo SHARE2_DS_OK
