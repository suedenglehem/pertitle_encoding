#!/usr/bin/env bash
# Probe tsduck.io TS corpus: test-decode 30 s from first file of each category,
# report decoded dimensions/fps. Files are untrusted downloads: read-only use,
# output into pertitle work dirs.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
S=/dd2/andrei/claude/tsduck/files/streams
cd /tmp
for d in "$S"/*/; do
  cat=$(basename "$d")
  f=$(find "$d" -name "*.ts" -size +5M | head -1)
  [ -z "$f" ] && { echo "$cat: no >5M ts"; continue; }
  out=$($FF -hide_banner -v error -probesize 200M -analyzeduration 200M -ss 10 -t 30 \
      -i "$f" -map 0:v:0 -vf "fps=25,scale=1280:720:flags=area,format=yuv420p" \
      -frames:v 30 -c:v libx264 -preset ultrafast -crf 8 -an -f mp4 /tmp/probe_$cat.mp4 2>&1 | head -1)
  if [ -s /tmp/probe_$cat.mp4 ]; then
    d2=$($F/ffprobe_g -v quiet -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$f" 2>/dev/null | head -1)
    echo "$cat: OK ($(basename "$f")) srcdims=$d2"
  else
    echo "$cat: FAIL ${out:0:60}"
  fi
done
