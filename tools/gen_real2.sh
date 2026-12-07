#!/usr/bin/env bash
# Corpus expansion from tsduck.io TS streams (11 decoded-OK categories).
# Normalize to pipeline format: 1280x720, 25 fps, yuv420p, 30 s, no audio.
# Sources are untrusted downloads: read-only, output into phase1 work dir.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
S=/dd2/andrei/claude/tsduck/files/streams
W=/dd2/andrei/pertitle/phase1
cd "$W"
VF="fps=25,scale=1280:720:flags=area,format=yuv420p"
declare -a SRC=(
  "astra-sgt/astra-12604H-2025-05-02.ts"
  "australia-dttv/Ten.ts"
  "brazil-dttv-rio/GloboRJ-20250114-185336.ts"
  "brazil-isdb-tb/TS2band.ts"
  "france-dttv/tnt-uhf26-514MHz-2019-01-22.ts"
  "france-dvbt2-uhd/tnt-paris-uhf-24.ts"
  "italy-sardinia-dttv/mux1rai.ts"
  "poland-dttv-warsaw/PL_DVB-T2_2023-11-10_MUX_BCAST_490MHz.ts"
  "russia-dttv/DVB-T_666000_H_0-41.ts"
  "uk-freeview/506000000.ts"
  "usa-atsc/551.ts"
)
i=8  # real9..real19
for f in "${SRC[@]}"; do
  i=$((i+1))
  out=real${i}.mp4
  if [ -f "$out" ]; then echo "$out exists"; continue; fi
  $FF -y -hide_banner -loglevel warning -probesize 200M -analyzeduration 200M \
      -ss 10 -t 30 -i "$S/$f" -map 0:v:0 -vf "$VF" \
      -c:v libx264 -preset medium -crf 8 -an "$out"
  [ -s "$out" ] && echo "built $out from $f" || echo "FAILED $out from $f"
done
echo REAL2_NORM_OK
