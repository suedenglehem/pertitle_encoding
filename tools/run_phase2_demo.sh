#!/usr/bin/env bash
# GOP-VMAF phase-2 demo: LEARNED model allocation (1-pass) vs x264 2-pass ABR
# at matched bitrate. H.264 CPU. Requires trained models/model.joblib.
# Outputs are tagged by source clip name: base_TAG.mp4, opt_TAG.mp4, vmaf_*_TAG.json.
set -euo pipefail

F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
FP=$F/ffprobe_g
T=/dd2/andrei/pertitle/tools
W=/dd2/andrei/pertitle/phase1
PY=/dd2/andrei/pertitle/.venv/bin/python
SRC=${1:-$W/clip.mp4}
GOP=${2:-48}
TARGET_KBPS=${3:-800}
P05W=${4:-0.0}
MODEL=${5:-/dd2/andrei/pertitle/models/model.joblib}
OBJ=${6:-mean}
PRESET=medium
BASE_CRF=${BASE_CRF:-28}
TAG=$(basename "$SRC"); TAG="${TAG%.*}"
MTAG=$(basename "$MODEL" .joblib)
BASE=$W/base_$TAG.mp4; OPT=$W/opt_${MTAG}_${TAG}_w${P05W}_${OBJ}.mp4
VB=$W/vmaf_base_$TAG.json; VO=$W/vmaf_model_${MTAG}_${TAG}_w${P05W}_${OBJ}.json
FEAT=$W/features_$TAG.json

cd "$W"

if [ ! -f "$BASE" ] || [ ! -f "$VB" ]; then
    echo "== [1/5] baseline: x264 2-pass ABR ${TARGET_KBPS}k on $TAG"
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -b:v ${TARGET_KBPS}k -pass 1 -an -f null /dev/null
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -b:v ${TARGET_KBPS}k -pass 2 -an "$BASE"
    $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$BASE" \
        -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$VB" -f null -
fi

echo "== [2/5] features ($TAG)"
$PY -I $T/extract_features.py "$SRC" $GOP --out "$FEAT" --stats-log "$W/stats_$TAG.log"

echo "== [3/5] learned allocation + bitrate calibration (damped, best-iter kept)"
BETA=0.0
BEST_DIFF=1e9
for ITER in $(seq 0 11); do
    # adaptive beta: re-anchor the allocation to the shifted operating point
    CRF=$(python3 -I -c "print(round($BASE_CRF+$BETA,2))")
    OFF=$($PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET_KBPS --p05-weight $P05W \
        --objective $OBJ --base-crf $CRF --gop $GOP --out "$W/offsets_model_${TAG}_w${P05W}_${OBJ}.json" | tail -1)
    OFF=$(python3 -I -c "
import json
o=json.load(open('offsets_model_${TAG}_w${P05W}_${OBJ}.json'))['offsets']
o=[round(max(-51,min(51,x)),2) for x in o]
print(','.join(str(x) for x in o).replace(',','\\\\,'))")
    IT=$W/opt_model_${TAG}_it$ITER.mp4
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -crf $CRF -vf "qp_probe=gop=$GOP:offsets=$OFF" -an "$IT"
    BITS=$($FP -v quiet -show_entries format=size -of csv=p=0 "$IT")
    DUR=$($FP -v quiet -show_entries format=duration -of csv=p=0 "$IT")
    KBPS=$(python3 -I -c "print(round($BITS*8/$DUR/1000,1))")
    echo "iter $ITER: beta=$BETA -> ${KBPS} kbps (target ${TARGET_KBPS})"
    # keep the encode closest to target
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)<$BEST_DIFF else 1)"; then
        BEST_DIFF=$(python3 -I -c "print(abs($KBPS-$TARGET_KBPS))")
        cp "$IT" "$OPT"
    fi
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)/$TARGET_KBPS<0.015 else 1)"; then
        echo "bitrate matched within 1.5%"; break
    fi
    BETA=$(python3 -I -c "
import math
b=$BETA + 2.4*math.log2($KBPS/$TARGET_KBPS)   # damped: 3.2/octave sensitivity, gain 0.75
print(round(max(-25,min(25,b)),2))")
done

echo "== [4/5] VMAF: optimizer"
$FF -y -hide_banner -loglevel warning -i "$SRC" -i "$OPT" \
    -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$VO" -f null -

echo "== [5/5] report"
$PY -I $T/summarize.py "$BASE" "$OPT" "$SRC" "$VB" "$VO" $GOP
