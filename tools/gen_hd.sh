#!/usr/bin/env bash
# In-regime corpus: 1080p25 clips from tsduck HD originals (broadcast-rate sources,
# 2-30 Mbps). Normalize: 1920x1080, 25 fps, yuv420p, 30 s, near-lossless crf8 intermediate.
# Sources are untrusted downloads: read-only, outputs into phase1 work dir.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
S=/dd2/andrei/claude/tsduck/files/streams
W=/dd2/andrei/pertitle/phase1
cd "$W"
VF_P="fps=25,scale=1920:1080:flags=area,format=yuv420p"
VF_I="yadif=0:-1:0,fps=25,scale=1920:1080:flags=area,format=yuv420p"
declare -a SRC=(
  "hd1|$VF_P|france-dvbt2-uhd/tnt-paris-uhf-24.ts"
  "hd2|$VF_P|uk-freeview/546000000.ts"
  "hd3|$VF_I|usa-atsc/599.ts"
  "hd4|$VF_I|usa-atsc/605.ts"
  "hd5|$VF_I|uk-italy-bskyb/sky_282E_10714.ts"
  "hd6|$VF_I|uk-italy-bskyb/sky_italia_130E_11842.ts"
)
for e in "${SRC[@]}"; do
  IFS='|' read -r tag vf f <<< "$e"
  out=${tag}.mp4
  if [ -f "$out" ]; then echo "$out exists"; continue; fi
  $FF -y -hide_banner -loglevel warning -probesize 200M -analyzeduration 200M \
      -ss 10 -t 30 -i "$S/$f" -map 0:v:0 -vf "$vf" \
      -c:v libx264 -preset medium -crf 8 -an "$out"
  [ -s "$out" ] && echo "built $out from $f" || echo "FAILED $out from $f"
done
echo HD_NORM_OK
