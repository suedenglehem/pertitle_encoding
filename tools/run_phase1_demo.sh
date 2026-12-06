#!/usr/bin/env bash
# GOP-VMAF phase-1 demo: 1-pass content-aware controller vs 2-pass fixed-param x264
# at matched average bitrate (H.264, CPU, libx264).
set -euo pipefail

F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
FP=$F/ffprobe_g
T=/dd2/andrei/pertitle/tools
W=/dd2/andrei/pertitle/phase1
SRC=$W/clip.mp4
GOP=48
TARGET_KBPS=800
PRESET=medium
BASE_CRF=28
ALPHA=4.0
MAXD=8

cd "$W"

echo "== [1/6] baseline: x264 2-pass ABR ${TARGET_KBPS}k (fixed parameter set)"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
    -b:v ${TARGET_KBPS}k -pass 1 -an -f null /dev/null
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
    -b:v ${TARGET_KBPS}k -pass 2 -an base.mp4

echo "== [2/6] content features (signalstats RS+DT+BITS -> per-GOP)"
python3 -I $T/extract_features.py "$SRC" $GOP --out features.json

echo "== [3/6] controller plan + bitrate calibration (1-pass encodes)"
BETA=0.0
for ITER in 0 1 2 3 4 5; do
    OFF=$(python3 -I $T/plan_offsets.py features.json --alpha $ALPHA --beta $BETA --max-delta $MAXD --out offsets.json | tail -1)
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -crf $BASE_CRF -vf "qp_probe=gop=$GOP:offsets=$OFF" -an opt.mp4
    BITS=$($FP -v quiet -show_entries format=size -of csv=p=0 opt.mp4)
    DUR=$($FP -v quiet -show_entries format=duration -of csv=p=0 opt.mp4)
    KBPS=$(python3 -I -c "print(round($BITS*8/$DUR/1000,1))")
    echo "iter $ITER: beta=$BETA -> ${KBPS} kbps (target ${TARGET_KBPS})"
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)/$TARGET_KBPS<0.03 else 1)"; then
        echo "bitrate matched within 3%"; break
    fi
    BETA=$(python3 -I -c "
import math
b=$BETA + 3.2*math.log2($KBPS/$TARGET_KBPS)
print(round(max(-25,min(25,b)),2))")
done

echo "== [4/6] VMAF: baseline"
$FF -y -hide_banner -loglevel warning -i "$SRC" -i base.mp4 \
    -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=vmaf_base.json" -f null -

echo "== [5/6] VMAF: optimizer"
$FF -y -hide_banner -loglevel warning -i "$SRC" -i opt.mp4 \
    -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=vmaf_opt.json" -f null -

echo "== [6/6] report"
python3 -I $T/summarize.py base.mp4 opt.mp4 "$SRC" vmaf_base.json vmaf_opt.json $GOP
