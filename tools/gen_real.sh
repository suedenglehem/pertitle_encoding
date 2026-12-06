#!/usr/bin/env bash
# Real-footage corpus: normalize 8 diverse files from /dd2/andrei/fass/media/input
# to pipeline format: 1280x720, 25 fps, yuv420p, 30 s, no audio.
set -euo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
I=/dd2/andrei/fass/media/input
W=/dd2/andrei/pertitle/phase1
cd "$W"
VF="fps=25,scale=1280:720:flags=area,format=yuv420p"
i=0
declare -a FILES=(
  1_compliance.mp4 2_input1.ts 16_input1.mp4 23_multiplex_a.ts
  32_input2.mp4 40_main.mp4 43_input1.ts 46_input1.ts
)
for f in "${FILES[@]}"; do
  i=$((i+1))
  out=real${i}.mp4
  if [ -f "$out" ]; then echo "$out exists"; continue; fi
  $FF -y -hide_banner -loglevel warning -ss 5 -t 30 -i "$I/$f" \
      -vf "$VF" -c:v libx264 -preset medium -crf 8 -an "$out"
  echo "built $out from $f"
done
echo REAL_NORM_OK
