#!/usr/bin/env bash
# Salvage multi-program tsduck muxes: each mux carries several TV programmes;
# -map 0:v:N (Nth video ordinal) extracts each programme's video → one clip each.
# Categories here are the probe-FAILed multi-program muxes. T2MI categories are
# skipped (ffmpeg cannot demux T2MI). Sources untrusted: read-only, outputs to phase1.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
FP=$F/ffprobe_g
S=/dd2/andrei/claude/tsduck/files/streams
W=/dd2/andrei/pertitle/phase1
VF="fps=25,scale=1280:720:flags=area,format=yuv420p"
# (netherlands/spain-astra/hotbird/france-astra dirs are empty — nothing to salvage)
declare -a CATS=(japan-dttv japan-nippontv uk-italy-bskyb)
i=19  # real20+
MAXPERMUX=4
> /tmp/salvage_list.txt
for c in "${CATS[@]}"; do
  n=0
  for f in $(find "$S/$c" -name "*.ts" -size +5M 2>/dev/null | head -5); do
    [ $n -ge $MAXPERMUX ] && break
    # video ordinals (0-based among video streams): width>=640 (HD) OR width==0
    # (probe 0x0 — ISDB-T HD mpeg2 that ffmpeg sizes only at decode; decodes fine,
    # proven on japan AAB.ts). 1seg (320x180) is excluded and fails decode anyway.
    mapfile -t vids < <($FP -v quiet -probesize 200M -analyzeduration 200M \
        -show_entries stream=codec_type,width -of csv=p=0 "$f" 2>/dev/null \
        | awk -F, '$1=="video"{vi++; if($2>=640 || $2==0) print vi-1}')
    for vi in "${vids[@]}"; do
      [ $n -ge $MAXPERMUX ] && break
      pair="$c|$(basename "$f")|$vi"
      grep -qF "$pair" /tmp/salvage_history.txt 2>/dev/null && continue
      i=$((i+1)); out=$W/real${i}.mp4
    if $FF -y -hide_banner -loglevel warning -probesize 200M -analyzeduration 200M \
        -ss 10 -t 30 -i "$f" -map "0:v:$vi" -vf "$VF" \
        -c:v libx264 -preset medium -crf 8 -an "$out" 2>/dev/null \
       && [ -s "$out" ] \
       && awk -v D="$($FP -v quiet -show_entries format=duration -of csv=p=0 "$out")" 'BEGIN{exit !(D>=12)}'; then
      echo "real$i $c vstream_ordinal=$vi" >> /tmp/salvage_list.txt
      echo "$pair" >> /tmp/salvage_history.txt
      echo "built real$i from $c vid#ordinal=$vi"
      n=$((n+1))
    else
      echo "FAILED real$i from $c vid#ordinal=$vi"
      rm -f "$out"
    fi
    done
  done
done
echo SALVAGE_NORM_OK
