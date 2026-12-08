#!/usr/bin/env bash
# One-command one-pass content-aware GOP optimizer: features -> learned
# allocation -> single encode with per-GOP QP offsets -> report.
# No measurement loop: the model IS the controller. Logs the controls applied
# and per-GOP predicted vs measured bits (PRD: "reports what was applied").
#
# Usage: optimize.sh SRC.mp4 --codec libsvtav1 --target-kbps 4000 \
#            [--model models/model_av1.joblib] [--gop 48] [--base-crf auto] \
#            [--objective mean|log] [--p05-weight 0.0] [--kappa auto] \
#            [--preset auto] [--out OUT.mp4] [--report REPORT.json]
set -euo pipefail

F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF="nice -n 10 $F/ffmpeg_g"
FP="nice -n 10 $F/ffprobe_g"
T=/dd2/andrei/pertitle/tools
PY=/dd2/andrei/pertitle/.venv/bin/python

SRC=""; CODEC="libsvtav1"; TARGET=4000; MODEL=/dd2/andrei/pertitle/models/model_av1.joblib
GOP=48; BASE="auto"; OBJ=mean; P05W=0.0; KAPPA="auto"; PRESET="auto"
OUT=""; REPORT=""; GRIDF="auto"; MAXRATE=""; BUFSIZE=""

while [[ $# -gt 0 ]]; do case "$1" in
    --codec) CODEC=$2; shift 2;; --target-kbps) TARGET=$2; shift 2;;
    --model) MODEL=$2; shift 2;; --gop) GOP=$2; shift 2;;
    --base-crf) BASE=$2; shift 2;; --objective) OBJ=$2; shift 2;;
    --p05-weight) P05W=$2; shift 2;; --kappa) KAPPA=$2; shift 2;;
    --preset) PRESET=$2; shift 2;; --out) OUT=$2; shift 2;;
    --report) REPORT=$2; shift 2;; --grid-floor) GRIDF=$2; shift 2;;
    --maxrate-kbps) MAXRATE=$2; shift 2;; --bufsize-kbits) BUFSIZE=$2; shift 2;;
    -*) echo "unknown option $1" >&2; exit 2;;
    *) SRC=$1; shift;;
esac; done
[ -f "$SRC" ] || { echo "usage: optimize.sh SRC.mp4 --codec C --target-kbps N" >&2; exit 2; }
TAG=$(basename "$SRC"); TAG="${TAG%.*}"
[ -n "$OUT" ]    || OUT=$(dirname "$SRC")/opt1p_${TAG}_${TARGET}_${CODEC}.mp4
[ -n "$REPORT" ] || REPORT=$(dirname "$SRC")/opt1p_${TAG}_${TARGET}_${CODEC}.json
FEAT=$(dirname "$OUT")/features_${TAG}.json; OFFJSON=$(dirname "$OUT")/offsets_1p_${TAG}_${TARGET}.json

# codec defaults: preset, actuator slope, model grid floor, qp_probe wiring
if [[ "$PRESET" == auto ]]; then
    case "$CODEC" in *nvenc*) PRESET=p4;; libsvtav1) PRESET=8;; *) PRESET=medium;; esac; fi
if [[ "$KAPPA" == auto ]]; then
    # offsets move bits at 1/kappa of the model's crf slope; SVT-AV1 segment QP
    # offsets are ~7x flatter than crf (measured 1.1%/unit vs 7.6%/unit on sh4)
    if [[ "$CODEC" == libsvtav1 ]]; then KAPPA=7.0; else KAPPA=1.0; fi; fi
if [[ "$GRIDF" == auto ]]; then
    if [[ "$CODEC" == libsvtav1 ]]; then GRIDF=18; else GRIDF=18; fi; fi
ROIFLAG=""; CRFOPT="-crf"
if [[ "$CODEC" == *nvenc* ]]; then CRFOPT="-qp"; fi
if [[ "$CODEC" == libsvtav1 ]]; then ROIFLAG="-roi_side 1"; fi

echo "== features ($TAG, gop $GOP)"
nice -n 10 $PY -I $T/extract_features.py "$SRC" $GOP --out "$FEAT" \
    --stats-log $(dirname "$OUT")/stats_${TAG}.log

if [[ "$BASE" == auto ]]; then
    echo "== base crf auto-match (model-predicted total = ${TARGET} kbps)"
    BASE=$($PY -I -c "
import json,sys,numpy as np,joblib
sys.path.insert(0,'$T'); import fvec
M=joblib.load('$MODEL')['models']
feats=json.load(open('$FEAT'))['gops']; nf=json.load(open('$FEAT'))['frames']
dur=nf/25.0  # video frames / fps: container duration can follow a longer audio stream
tgt=$TARGET*1000/8*dur
best,min_d=None,1e30
for c in np.arange(14.0,44.0,0.5):
    t=sum(max(np.exp(M['bits'].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0) for g in feats)
    last=nf-(len(feats)-1)*$GOP
    if 0<last<$GOP: t*=(1+(last/$GOP-1)/len(feats))  # last-GOP scale is small; keep monotone
    d=abs(t-tgt)
    if d<min_d: best,min_d=c,d
print(best)")
fi
echo "base crf = $BASE, actuator kappa = $KAPPA, preset = $PRESET"

echo "== allocation (one-pass, Lagrangian over learned curves)"
$PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET --fps 25 \
    --base-crf "$BASE" --gop $GOP --objective "$OBJ" --p05-weight "$P05W" \
    --grid-floor "$GRIDF" --grid-step 0.5 --actuator-kappa "$KAPPA" --out "$OFFJSON" > /dev/null

VBVOPT=""; LEVELOPT="$CRFOPT $BASE"
if [[ -n "$MAXRATE" ]]; then
    # CBR mode: the encoder's ABR+VBV locks the level (rate = target by
    # construction; a CRF-trained model can't predict VBV-clamped bits), so the
    # learned offsets enter as ZERO-MEAN per-GOP shape. VBV simulation shapes
    # them to the buffer (no under/overflow), zero-mean keeps ABR's level.
    VBVOPT="-maxrate ${MAXRATE}k -bufsize ${BUFSIZE:-$MAXRATE}k"
    LEVELOPT="-b:v ${TARGET}k"
    echo "== VBV-aware allocation (bufsize ${BUFSIZE:-$MAXRATE} kbits, drain ${MAXRATE} kbps)"
    $PY -I $T/vbv.py --offsets "$OFFJSON" --features "$FEAT" --model "$MODEL" \
        --base-crf "$BASE" --target-kbps "$TARGET" --bufsize-kbits "${BUFSIZE:-$MAXRATE}" \
        --gop $GOP --kappa "$KAPPA" --out "$OFFJSON.vbv.json"
    mv "$OFFJSON.vbv.json" "$OFFJSON"
fi

OFF=$(python3 -I -c "
import json
d=json.load(open('$OFFJSON'))
o=d.get('offsets_vbv', d['offsets'])
if '$MAXRATE':
    m=sum(o)/len(o); o=[x-m for x in o]   # CBR shape: level is ABR's, offsets are shape
print(','.join(str(round(max(-51,min(51,x)),2)) for x in o).replace(',','\\\\,'))")

echo "== encode (1 pass, applied offsets: $OFF)"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v "$CODEC" -preset "$PRESET" \
    $ROIFLAG $LEVELOPT $VBVOPT -vf "qp_probe=gop=$GOP:offsets=$OFF" -an "$OUT" 2>"$REPORT.enc.log"
grep -ci "vbv\|underflow\|overflow" "$REPORT.enc.log" > "$REPORT.vbvwarn" || true

echo "== report"
$PY -I - <<EOF
import json, subprocess, os, sys, numpy as np, joblib
sys.path.insert(0,"$T"); import fvec
FP="$F/ffprobe_g"; env=dict(os.environ, LD_LIBRARY_PATH="$LD_LIBRARY_PATH")
size=int(subprocess.check_output([FP,"-v","quiet","-show_entries","format=size","-of","csv=p=0","$OUT"],text=True,env=env).strip())
dur=float(subprocess.check_output([FP,"-v","quiet","-show_entries","format=duration","-of","csv=p=0","$OUT"],text=True,env=env).strip())
kbps=round(size*8/dur/1000,1)
out=subprocess.check_output([FP,"-v","quiet","-select_streams","v:0","-show_entries","packet=pts,size","-of","csv=p=0","$OUT"],text=True,env=env)
rows=sorted((l.split(",") for l in out.strip().splitlines() if l.strip()), key=lambda r: float(r[0]))
meas={}
for i,(_,s) in enumerate(rows): meas.setdefault(i//$GOP,[]).append(int(s))
meas={g:sum(v) for g,v in meas.items()}
d=json.load(open("$OFFJSON"))
M=joblib.load("$MODEL")["models"]; feats=json.load(open("$FEAT"))["gops"]
crfs=[float("$BASE")+o*float("$KAPPA") for o in d["offsets"]]
pred=[float(max(np.exp(M["bits"].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0)) for c,g in zip(crfs,feats)]
rep={"src":"$SRC","codec":"$CODEC","preset":"$PRESET","base_crf":float("$BASE"),
     "kappa":float("$KAPPA"),"gop":$GOP,"target_kbps":$TARGET,"objective":"$OBJ",
     "p05_weight":$P05W,"measured_kbps":kbps,"pred_kbps":round(sum(pred)*8/dur/1000,1),
     "offsets_requested":d["offsets"],"offsets_applied":d.get("offsets_vbv",d["offsets"]),
     "crfs_effective":[round(c,2) for c in crfs],
     "pred_bits_gop":[round(p) for p in pred],
     "meas_bits_gop":[meas.get(i) for i in range(len(pred))]}
if "vbv_trajectory_kbits" in d:
    rep["vbv"]={"maxrate_kbps":float("$MAXRATE"),"bufsize_kbits":float("$BUFSIZE"),
                "trajectory_kbits":d["vbv_trajectory_kbits"],
                "residual_violations":d["vbv_residual_violations"],
                "encoder_vbv_warnings":int(open("$REPORT.vbvwarn").read().strip() or 0)}
json.dump(rep,open("$REPORT","w"),indent=1)
print(f"measured {kbps} kbps vs target $TARGET (model predicted {rep['pred_kbps']})")
print("offsets applied:", [round(o,2) for o in d["offsets"]])
print("report:", "$REPORT")
EOF
