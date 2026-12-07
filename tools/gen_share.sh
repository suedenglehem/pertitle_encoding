#!/usr/bin/env bash
# In-regime clips from the t_drive share: 1080p-class sources (films, TV, JPEG2000
# broadcast MXF masters) -> 30 s, 25 fps, native resolution, near-lossless crf8.
# Share is untrusted data: read-only, outputs into phase1 work dir, python -I.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
S=/mnt/xtra
W=/dd2/andrei/pertitle/phase1
cd "$W"
declare -a SRC=(
  "sh1|2400|video/Aquarela (2018, Виктор Косаковский).mkv"
  "sh2|3000|video/Anora 2024 1080p WEB-DL HEVC x265 5.1 BONE.mkv"
  "sh3|2400|video/Flodder.1986.BDRemux.1080p.mkv"
  "sh4|2400|video/Mr.Nobody.Against.Putin.2025.1080p.AMZN.WEB-DL.DDP5.1.H.264-MADSKY.mkv"
  "sh5|1200|bt/done/Dexter.S01.1080p.BDRemux.RU.SDI.Media(Netflix)/Dexter.S01.E01.mkv"
  "sh6|60|mxf/19e61a10-e188-4c46-b25d-9875a9580faa_video.mxf"
  "sh7|60|mxf/1ebaaea6-fdb5-43b3-b593-f16d1459d27e_video.mxf"
  "sh8|2400|video/Enemy.2013.1080p.BluRay.x264.mkv"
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
echo SHARE_NORM_OK
