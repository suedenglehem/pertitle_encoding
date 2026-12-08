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
GLOBALCAL=${GLOBALCAL:-0}   # 1 = global bits calibration + full re-allocation per iter
HYBRIDCAL=${HYBRIDCAL:-0}   # 1 = global scale applied to per-GOP measured-bits update
LINEARCAL=${LINEARCAL:-0}   # 1 = per-iter linear bits calibration bits'=a+b*pred (fixes slope)
VMAGRAD=${VMAGRAD:-0}       # 1 = VMAF-in-the-loop: per-GOP measured quality gradient
FLOOR=${FLOOR:-0.0}         # per-GOP bits floor fraction of equal share (anti-starvation)
GRIDF=${GRIDF:-22}          # allocation crf grid floor: match model's training grid (18 for in-regime hd model)
GRIDSTEP=${GRIDSTEP:-1.0}   # crf grid step: 0.5 at high bitrate (1 crf ~6% bits -> integer grid quantizes rate hit)
BITSCALE=${BITSCALE:-1.0}   # persistent multiplicative bits calibration
PRESET=medium
CODEC=${CODEC:-libx264}   # libx265 for the h265 phase (qp_probe ROI -> libx265 quantOffsets)
# NVENC ignores -crf (hevc_nvenc has no crf private option); its constqp knob is -qp.
CRFOPT="-crf"
if [[ "$CODEC" == *nvenc* ]]; then CRFOPT="-qp"; PRESET=p4; fi
# libsvtav1: qp_probe ROI side data -> SVT-AV1 ROI_MAP_EVENT segment QP delta.
# Its private "preset" option is the numeric enc_mode (0-13); 8 == medium.
ROIFLAG=""
if [[ "$CODEC" == "libsvtav1" ]]; then ROIFLAG="-roi_side 1"; PRESET=8; fi
BASE_CRF=${BASE_CRF:-28}
# CBR/VBV mode: append encoder VBV to baseline + loop encodes. The per-GOP
# measured-bits loop closes the VBV rate bias the CRF-trained model can't see.
VBVOPT=""
if [[ -n "${MAXRATE:-}" ]]; then VBVOPT="-maxrate ${MAXRATE}k -bufsize ${BUFSIZE:-${MAXRATE}}k"; fi
# CBR shape mode: the encoder's own ABR+VBV locks the level (rate = target by
# construction), the learned offsets enter as ZERO-MEAN per-GOP shape. The
# crf-based calibration loops can't reach a VBV-clamped target (model curve is
# VBV-blind); under VBV, shape is the product lever, level is the encoder's.
BVK=${BVK:-$TARGET_KBPS}   # CBR: encoder ABR level knob, calibrated to land measured on target
if [[ -n "${MAXRATE:-}" ]]; then LEVELOPT="-b:v ${BVK}k"; else LEVELOPT="$CRFOPT $BASE_CRF"; fi
TAG=$(basename "$SRC"); TAG="${TAG%.*}"
MTAG=$(basename "$MODEL" .joblib)
BASETAG=${BASETAG:-}   # suffix to separate CBR/VBV baselines from plain-ABR ones
BASE=$W/base_${TAG}_${TARGET_KBPS}_${CODEC}${BASETAG}.mp4; OPT=$W/optloop_${MTAG}_${TAG}_w${P05W}_${OBJ}_${TARGET_KBPS}_${CODEC}${BASETAG}.mp4
VB=$W/vmaf_base_${TAG}_${TARGET_KBPS}${BASETAG}.json; VO=$W/vmaf_loop_${MTAG}_${TAG}_w${P05W}_${OBJ}_${TARGET_KBPS}${BASETAG}.json
FEAT=$W/features_$TAG.json
OFFJSON=$W/offsets_loop_${TAG}_w${P05W}_${OBJ}.json

cd "$W"

if [ ! -f "$BASE" ] || [ ! -f "$VB" ]; then
    if [[ "$CODEC" == *nvenc* ]]; then
        # NVENC has no 2-pass: baseline = plain single-pass VBR at target rate
        echo "== baseline: $CODEC 1-pass VBR ${TARGET_KBPS}k on $TAG"
        $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v $CODEC -preset "$PRESET" \
            -rc vbr -b:v ${TARGET_KBPS}k $VBVOPT -an "$BASE"
    else
        echo "== baseline: $CODEC 2-pass ABR ${TARGET_KBPS}k on $TAG"
        $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v $CODEC -preset "$PRESET" \
            -b:v ${TARGET_KBPS}k $VBVOPT -pass 1 -an -f null /dev/null
        $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v $CODEC -preset "$PRESET" \
            -b:v ${TARGET_KBPS}k $VBVOPT -pass 2 -an "$BASE"
    fi
    $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$BASE" \
        -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$VB" -f null -
fi

echo "== features ($TAG)"
$PY -I $T/extract_features.py "$SRC" $GOP --out "$FEAT" --stats-log "$W/stats_$TAG.log"

echo "== per-GOP closed-loop calibration ($NITER iters)"
# initial allocation at base crf
$PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET_KBPS \
    --p05-weight $P05W --objective $OBJ --base-crf $BASE_CRF --gop $GOP \
    --floor-frac $FLOOR --grid-floor $GRIDF --grid-step $GRIDSTEP --out "$OFFJSON" > /dev/null
BEST_DIFF=1e9
for ITER in $(seq 1 $NITER); do
    OFF=$(python3 -I -c "
import json
o=json.load(open('$OFFJSON'))['offsets']
if '$MAXRATE':
    m=sum(o)/len(o); o=[x-m for x in o]   # CBR shape: level belongs to ABR, offsets are shape
print(','.join(str(round(max(-51,min(51,x)),2)) for x in o).replace(',','\\\\,'))")
    IT=$W/optloop_${TAG}_it$ITER.mp4
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v $CODEC -preset "$PRESET" \
        $ROIFLAG $LEVELOPT $VBVOPT -vf "qp_probe=gop=$GOP:offsets=$OFF" -an "$IT"
    BITS=$($FP -v quiet -show_entries format=size -of csv=p=0 "$IT")
    DUR=$($FP -v quiet -show_entries format=duration -of csv=p=0 "$IT")
    KBPS=$(python3 -I -c "print(round($BITS*8/$DUR/1000,1))")
    echo "iter $ITER: -> ${KBPS} kbps (target ${TARGET_KBPS})"
    if python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)<$BEST_DIFF else 1)"; then
        BEST_DIFF=$(python3 -I -c "print(abs($KBPS-$TARGET_KBPS))")
        cp "$IT" "$OPT"
    fi
    if [ "$VMAGRAD" != 1 ] && python3 -I -c "exit(0 if abs($KBPS-$TARGET_KBPS)/$TARGET_KBPS<0.01 else 1)"; then
        echo "bitrate matched within 1%"; break
    fi
    if [[ -n "${MAXRATE:-}" ]]; then
        # CBR shape mode: calibrate the encoder's ABR level (b:v) to land the
        # average on target; maxrate stays fixed (peak bound). Measured: x264
        # 1-pass VBV pins the average at 81-95% of maxrate and b:v saturates
        # while VBV is tight — with maxrate at 1.12x target the buffer is loose
        # enough that b:v becomes the level knob (1-pass ABR spends ~95% of b:v).
        BVK=$(python3 -I -c "print(round($BVK*$TARGET_KBPS/$KBPS,1))")
        LEVELOPT="-b:v ${BVK}k"
        echo "iter $ITER: b:v calibrated -> ${BVK} kbps (measured $KBPS)"
        continue
    fi
    if [ "$VMAGRAD" = 1 ]; then
        # VMAF-in-the-loop: measure per-GOP VMAF of THIS encode, move bits from
        # saturated GOPs (high measured VMAF, marginal value low) to starved ones
        # (low VMAF, marginal value high), then re-center total bits on target via a
        # uniform crf shift on model-predicted bits. Quality-directed, not bits-parity.
        $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$IT" \
            -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$W/vmaf_itloop_$TAG.json" -f null -
        $PY -I - <<EOF
import json, sys, numpy as np, joblib
sys.path.insert(0,"$T"); import fvec
d=json.load(open("$OFFJSON")); offs=d["offsets"]
fr=json.load(open("$W/vmaf_itloop_$TAG.json"))["frames"]
vg={}
for f in fr: vg.setdefault(f["frameNum"]//$GOP,[]).append(f["metrics"]["vmaf"])
v=[float(np.mean(vg[i])) for i in range(len(offs))]
vbar=float(np.mean(v))
GAIN=float("$GAIN"); CAP=float("$CAP")
u=[max(-CAP,min(CAP,GAIN*(v[i]-vbar)/10.0)) for i in range(len(offs))]
new=[float(round(max(-51,min(51,offs[i]+u[i])),2)) for i in range(len(offs))]
# re-center: uniform crf shift so model-predicted total bits hits target
M=joblib.load("$MODEL")["models"]
feats=json.load(open("$FEAT"))["gops"]
def total(shift):
    crfs=[float("$BASE_CRF")+new[i]+shift for i in range(len(new))]
    return sum(max(np.exp(M["bits"].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0)
               for c,g in zip(crfs,feats))
target=float("$TARGET_KBPS")*1000/8*float("$DUR")
lo,hi=-20.0,20.0
for _ in range(30):
    mid=(lo+hi)/2
    if total(mid)>target: lo=mid
    else: hi=mid
sh=(lo+hi)/2
new=[float(round(max(-51,min(51,off+sh)),2)) for off in new]
d["offsets"]=new; d["crfs"]=[float("$BASE_CRF")+o for o in new]
json.dump(d,open("$OFFJSON","w"),indent=1)
print("vmaf-grad: vbar %.1f shifts"%vbar,[round(x,2) for x in u],"recenter %.2f"%sh)
EOF
        continue
    fi
    if [ "$GLOBALCAL" = 1 ]; then
        # global multiplicative calibration: scale = measured total bits / raw model
        # prediction at the current crfs; re-allocate over scaled curve (fixes systematic
        # bits over/under-prediction on out-of-domain content; per-GOP loop can't).
        SCALE=$($PY -I -c "
import json, sys, numpy as np, joblib
sys.path.insert(0,'$T'); import fvec
d=json.load(open('$OFFJSON'))
M=joblib.load('$MODEL')['models']
feats=json.load(open('$FEAT'))['gops']
raw=sum(max(np.exp(M['bits'].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0)
        for c,g in zip(d['crfs'],feats))
meas=$KBPS*1000/8*$DUR
print(round(max(0.1,min(10.0,meas/raw)),4))")
        echo "iter $ITER: global bits scale=$SCALE (measured/raw-predicted)"
        $PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET_KBPS \
            --p05-weight $P05W --objective $OBJ --base-crf $BASE_CRF --gop $GOP \
            --floor-frac $FLOOR --grid-floor $GRIDF --grid-step $GRIDSTEP \
            --bit-scale $SCALE --out "$OFFJSON" > /dev/null
        continue
    fi
    if [ "$HYBRIDCAL" = 1 ]; then
        # persistent global scale: per-GOP measured-bits update runs on SCALED model
        # predictions (fixes systematic bias multiplicatively, keeps per-GOP real
        # feedback for the distribution — the tail lever GLOBALCAL's re-allocation drops)
        SCALE=$($PY -I -c "
import json, sys, numpy as np, joblib
sys.path.insert(0,'$T'); import fvec
d=json.load(open('$OFFJSON'))
M=joblib.load('$MODEL')['models']
feats=json.load(open('$FEAT'))['gops']
raw=sum(max(np.exp(M['bits'].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0)
        for c,g in zip(d['crfs'],feats))
meas=$KBPS*1000/8*$DUR
print(round(max(0.1,min(10.0,meas/raw)),4))")
        BITSCALE=$SCALE
        echo "iter $ITER: hybrid global bits scale=$SCALE (per-GOP update on scaled pred)"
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
    pred[i]=float(max(np.exp(M["bits"].predict(x)[0])*$GOP*$BITSCALE,1.0))
new=[]
if "$LINEARCAL" == "1":
    # per-iter linear calibration bits'=a+b*pred over the (pred_i, real_i) pairs of THIS
    # encode: fixes systematic scale AND the flat-curve slope defect the multiplicative
    # scale can't reach (tree models under-react to crf steps on real content).
    pr=np.array(pred); rr=np.array([real.get(i,pred[i]) for i in range(n)])
    b,a=np.polyfit(pr,rr,1); b=max(0.05,float(b)); a=max(1.0,float(a))
    print(f"linear calib: bits' = {a:.0f} + {b:.3f}*pred")
    cal=a+b*pr
else:
    cal=np.array(pred)*float("$BITSCALE")
for i in range(n):
    r=real.get(i,pred[i])
    u=float("$GAIN")*np.log2(r/max(float(cal[i]),1.0))   # crf ~6 units per doubling; gain factor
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
