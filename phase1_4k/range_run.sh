#!/usr/bin/env bash
# 4K range-extension cells: uhd1 26s @1000/@3000 kbps for nvenc/av1/x265
# (README 4K section validated these codecs only @2000; x264 has the full
# 1000/2000/3000 grid). Arms + VMAF identical to tools/test.sh + run_4k_demo.sh.
# Usage: range_run.sh nvenc|av1|x265
set -uo pipefail
CODEC=${1:?nvenc|av1|x265}
cd /dd2/andrei/pertitle
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF="nice -n 10 $F/ffmpeg_g"
R=phase1_4k/range; mkdir -p $R
TNT26=/dd2/andrei/claude/tsduck/files/streams/france-dttv/tnt-uhf26-514MHz-2019-01-22.ts
[ "$CODEC" = nvenc ] && export CUDA_VISIBLE_DEVICES=1
VF="fps=25,scale=1280:720:flags=area,format=yuv420p"
vmaf() { # $1=tag $2=dist
  local j=$R/vmaf_uhd1_$1.json
  [ -s "$j" ] || $FF -y -hide_banner -loglevel error -nostdin -i phase1_4k720/uhd1.mp4 -i "$2" \
    -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$j" -f null - </dev/null 2>/dev/null
}
precut() { # $1=dest — same chain test.sh uses (fair A/B)
  [ -s "$1" ] || $FF -y -hide_banner -loglevel error -nostdin -ss 3600 -i "$TNT26" -t 26 \
    -map 0:v:0 -c:v libx264 -preset fast -crf 8 -pix_fmt yuv420p -an "$1" </dev/null
}
case $CODEC in
nvenc|av1)
  FLAG=h265; [ $CODEC = av1 ] && FLAG=av1
  for tg in 1000 3000; do
    tools/test.sh --input-file "$TNT26" --output1 $R/uhd1_${tg}_${CODEC}_plain.mp4 \
      --output2 $R/uhd1_${tg}_${CODEC}_opt.mp4 --target-bitrate $tg --target-resolution 1280x720 \
      --$FLAG --tbeg 3600 --duration 26 \
      > $R/uhd1_${tg}_${CODEC}_test.log 2>&1 && echo "test $tg OK" || echo "test $tg FAIL (see log)"
    vmaf ${tg}_${CODEC}_plain $R/uhd1_${tg}_${CODEC}_plain.mp4
    vmaf ${tg}_${CODEC}_opt   $R/uhd1_${tg}_${CODEC}_opt.mp4
    if [ $CODEC = av1 ]; then  # 1-pass VBR arm (apples-to-apples vs one-pass optimizer)
      INT=$R/uhd1_precut.mp4; precut $INT
      p1=$R/uhd1_${tg}_av1_1p.mp4
      [ -s $p1 ] || $FF -y -hide_banner -loglevel error -nostdin -i $INT -c:v libsvtav1 -preset 8 \
        -vf "$VF" -b:v ${tg}k -an $p1 </dev/null
      vmaf ${tg}_av1_1p $p1
    fi
    echo "$CODEC $tg done"
  done
  ;;
x265)
  INT=$R/uhd1_precut.mp4; precut $INT
  for tg in 1000 3000; do
    p=$R/uhd1_${tg}_x265_plain.mp4; o=$R/uhd1_${tg}_x265_opt.mp4
    [ -s $p ] || $FF -y -hide_banner -loglevel error -nostdin -i $INT -c:v libx265 -preset medium \
      -vf "$VF" -b:v ${tg}k -an $p </dev/null
    [ -s $o ] || tools/optimize.sh $INT --codec libx265 --target-kbps $tg \
      --model models/model_4k720_x265.joblib --scale 1280x720 --out $o \
      --report $R/uhd1_${tg}_x265_opt.json > $R/uhd1_${tg}_x265_opt.log 2>&1 \
      && echo "opt $tg OK" || echo "opt $tg FAIL (see log)"
    vmaf ${tg}_x265_plain $p; vmaf ${tg}_x265_opt $o
    echo "x265 $tg done"
  done
  ;;
esac
echo "${CODEC}_RANGE_DRIVER_COMPLETE"
