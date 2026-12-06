#!/usr/bin/env bash
# Phase-2 demo with PER-GOP closed-loop calibration: allocate() sets per-GOP
# target bits; each iteration encodes with current offsets, measures actual
# per-GOP bits, and moves each offset toward its target (crf ~6 per doubling).
# Keeps the encode whose total rate is closest to target. 1-pass learned.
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
NITER=${7:-8}
GAIN=${GAIN:-3.0}
CAP=${CAP:-4.0}
PRESET=medium
BASE_CRF=${BASE_CRF:-28}
TAG=$(basename "$SRC"); TAG="${TAG%.*}"
MTAG=$(basename "$MODEL" .joblib)
BASE=$W/base_${TAG}_${TARGET_KBPS}.mp4; OPT=$W/optloop_${MTAG}_${TAG}_w${P05W}_${OBJ}_${TARGET_KBPS}.mp4
VB=$W/vmaf_base_${TAG}_${TARGET_KBPS}.json; VO=$W/vmaf_loop_${MTAG}_${TAG}_w${P05W}_${OBJ}_${TARGET_KBPS}.json
FEAT=$W/features_$TAG.json
OFFJSON=$W/offsets_loop_${TAG}_w${P05W}_${OBJ}.json

cd "$W"

if [ ! -f "$BASE" ] || [ ! -f "$VB" ]; then
    echo "== baseline: x264 2-pass ABR ${TARGET_KBPS}k on $TAG"
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -b:v ${TARGET_KBPS}k -pass 1 -an -f null /dev/null
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -b:v ${TARGET_KBPS}k -pass 2 -an "$BASE"
    $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$BASE" \
        -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$VB" -f null -
fi

echo "== features ($TAG)"
$PY -I $T/extract_features.py "$SRC" $GOP --out "$FEAT" --stats-log "$W/stats_$TAG.log"

echo "== per-GOP closed-loop calibration ($NITER iters)"
# initial allocation at base crf
$PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET_KBPS \
    --p05-weight $P05W --objective $OBJ --base-crf $BASE_CRF --gop $GOP --out "$OFFJSON" > /dev/null
BEST_DIFF=1e9
for ITER in $(seq 1 $NITER); do
    OFF=$(python3 -I -c "
import json
o=json.load(open('$OFFJSON'))['offsets']
print(','.join(str(round(max(-51,min(51,x)),2)) for x in o).replace(',','\\\\,'))")
    IT=$W/optloop_${TAG}_it$ITER.mp4
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx264 -preset "$PRESET" \
        -crf $BASE_CRF -vf "qp_probe=gop=$GOP:offsets=$OFF" -an "$IT"
    BITS=$($FP -v quiet -show_entries format=size -of csv=p=0 "$IT")
    DUR=$($FP -v quiet -show_entries format=duration -of csv=p=0 "$IT")
    KBPS=$(python3 -I -c "print(round($BITS*8/$DUR/1000,1))")
    echo "iter $ITER: -> ${KBPS} kbps (target ${TARGET_KBPS})"
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)<$BEST_DIFF else 1)"; then
        BEST_DIFF=$(python3 -I -c "print(abs($KBPS-$TARGET_KBPS))")
        cp "$IT" "$OPT"
    fi
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)/$TARGET_KBPS<0.01 else 1)"; then
        echo "bitrate matched within 1%"; break
    fi
    # per-GOP update: move each offset toward its allocated target bits
    $PY -I - <<EOF
import json, subprocess, os
FP="$FP"; env=dict(os.environ, LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
out=subprocess.check_output([FP,"-v","quiet","-select_streams","v:0","-show_entries",
    "packet=pts,size","-of","csv=p=0","$IT"],text=True,env=env)
rows=[l.split(",") for l in out.strip().splitlines() if l.strip()]
rows.sort(key=lambda r: float(r[0]))
real={}
for i,(_,s) in enumerate(rows): real.setdefault(i// $GOP,[]).append(int(s))
real={g:sum(v) for g,v in real.items()}
d=json.load(open("$OFFJSON"))
tgt=d["pred_bits_total"]; offs=d["offsets"]; crfs=d["crfs"]
n=len(offs)
# per-GOP predicted target bits at allocated crf
pred=[]
for c in crfs: pred.append(None)
import joblib, sys, numpy as np
sys.path.insert(0,"$T"); import fvec
M=joblib.load("$MODEL")["models"]
feats=json.load(open("$FEAT"))["gops"]
for i,g in enumerate(feats):
    x=np.array([fvec.gop_x(crfs[i],g)])
    pred[i]=float(max(np.exp(M["bits"].predict(x)[0])*$GOP,1.0))
new=[]
for i in range(n):
    r=real.get(i,pred[i])
    u=float("$GAIN")*np.log2(r/pred[i])   # crf ~6 units per doubling; gain factor
    u=max(-float("$CAP"),min(float("$CAP"),u))   # per-GOP step cap: stability
    new.append(float(round(max(-51,min(51,offs[i]+u)),2)))
d["offsets"]=new
json.dump(d,open("$OFFJSON","w"),indent=1)
print("offsets updated:",new)
EOF
done

echo "== VMAF: loop optimizer"
$FF -y -hide_banner -loglevel warning -i "$SRC" -i "$OPT" \
    -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$VO" -f null -

echo "== report"
$PY -I $T/summarize.py "$BASE" "$OPT" "$SRC" "$VB" "$VO" $GOP
