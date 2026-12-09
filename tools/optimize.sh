#!/usr/bin/env bash
# One-command one-pass content-aware GOP optimizer: features -> learned
# allocation -> single encode with per-GOP QP offsets -> report.
# No measurement loop: the model IS the controller. Logs the controls applied
# and per-GOP predicted vs measured bits (PRD: "reports what was applied").
#
# Usage: optimize.sh SRC.mp4 --codec libsvtav1 --target-kbps 4000 \
#            [--model models/model_av1.joblib] [--gop 48] [--base-crf auto] \
#            [--objective mean|log] [--p05-weight 0.0] [--kappa auto] \
#            [--preset auto] [--out OUT.mp4] [--report REPORT.json] \
#            [--scale 1280x720]   # high-res (4K) input: downscale at encode+proxy
set -euo pipefail

F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
# FFBIN/FPBIN override: run the optimizer against an external ffmpeg
# (e.g. the static release in ffmpeg-docker/build/static-qp/). Default = tree build.
FF="nice -n 10 ${FFBIN:-$F/ffmpeg_g}"
FP="nice -n 10 ${FPBIN:-$F/ffprobe_g}"
T=/dd2/andrei/pertitle/tools
PY=/dd2/andrei/pertitle/.venv/bin/python

SRC=""; CODEC="libsvtav1"; TARGET=4000; MODEL=/dd2/andrei/pertitle/models/model_av1.joblib
GOP=48; BASE="auto"; OBJ=mean; P05W=0.0; KAPPA="auto"; PRESET="auto"
OUT=""; REPORT=""; GRIDF="auto"; MAXRATE=""; BUFSIZE=""; MUXRATE=""
FALLBACK=heuristic   # model unavailable/invalid: heuristic|encoder_default|error (PRD 13.2)
STRICT=0; DEVICE=auto; SCALE=""   # --scale WxH: high-res (4K) input -> downscale at encode
SCENECUT=off         # scene-cut-aware GOP boundaries: on|off|auto (PRD 8.3, acceptance 2)

while [[ $# -gt 0 ]]; do case "$1" in
    --codec) CODEC=$2; shift 2;; --target-kbps) TARGET=$2; shift 2;;
    --model) MODEL=$2; shift 2;; --gop) GOP=$2; shift 2;;
    --base-crf) BASE=$2; shift 2;; --objective) OBJ=$2; shift 2;;
    --p05-weight) P05W=$2; shift 2;; --kappa) KAPPA=$2; shift 2;;
    --preset) PRESET=$2; shift 2;; --out) OUT=$2; shift 2;;
    --report) REPORT=$2; shift 2;; --grid-floor) GRIDF=$2; shift 2;;
    --maxrate-kbps) MAXRATE=$2; shift 2;; --bufsize-kbits) BUFSIZE=$2; shift 2;;
    --fallback) FALLBACK=$2; shift 2;; --strict) STRICT=1; shift;;
    --device) DEVICE=$2; shift 2;; --scene-cut) SCENECUT=$2; shift 2;;
    --muxrate) MUXRATE=$2; shift 2;;
    --scale) SCALE=$2; shift 2;;
    -*) echo "unknown option $1" >&2; exit 2;;
    *) SRC=$1; shift;;
esac; done
[ -f "$SRC" ] || { echo "usage: optimize.sh SRC.mp4 --codec C --target-kbps N" >&2; exit 2; }
# device=cpu: reject GPU-only encoders (PRD 19: CUDA unavailable -> CPU fallback,
# explicit, never silent). CPU encoders run as-is (sklearn inference is CPU-only).
if [[ "$DEVICE" == cpu && "$CODEC" == *nvenc* ]]; then
    echo "device=cpu: $CODEC is GPU-only; choose a CPU encoder (libx264/libx265/libsvtav1)" >&2; exit 2; fi
TAG=$(basename "$SRC"); TAG="${TAG%.*}"
[ -n "$OUT" ]    || OUT=$(dirname "$SRC")/opt1p_${TAG}_${TARGET}_${CODEC}.mp4
[ -n "$REPORT" ] || REPORT=$(dirname "$SRC")/opt1p_${TAG}_${TARGET}_${CODEC}.json
FEAT=$(dirname "$OUT")/features_${TAG}.json; OFFJSON=$(dirname "$OUT")/offsets_1p_${TAG}_${TARGET}.json
mkdir -p "$(dirname "$OUT")" 2>/dev/null || true
[ -w "$(dirname "$OUT")" ] || { echo "output dir $(dirname "$OUT") not writable — pass --out" >&2; exit 2; }

# --scale WxH (4K sources -> 720p outputs): normalize to WxH@25 once as a
# near-lossless crf8 PROXY; scene detection, feature extraction AND the media
# gate run on the proxy (frame count/PTS 1:1 with the scaled output, geometry
# already matches), and the encode chain applies the identical scale filter.
VFSCALE=""; GATESRC="$SRC"
if [ -n "$SCALE" ]; then
    PROXY=$(dirname "$OUT")/proxy_${TAG}_${SCALE//x/_}.mp4
    VFSCALE="fps=25,scale=$SCALE:flags=area,format=yuv420p,"
    if [ ! -s "$PROXY" ]; then
        echo "== downscale proxy for features/gate ($SCALE)"
        $FF -y -hide_banner -loglevel error -nostdin -i "$SRC" \
            -vf "fps=25,scale=$SCALE:flags=area,format=yuv420p" \
            -c:v libx264 -preset fast -crf 8 -an "$PROXY" </dev/null || exit 2
    fi
    GATESRC="$PROXY"
fi

# scene-cut-aware boundaries (PRD 8.3): detect cuts, build variable-length GOP
# segments, force keyframes at cut timestamps so encoder structure matches the
# allocation. BND="" keeps the fixed grid.
BND=""; CUTSUF=""; FKOPT=""
if [[ "$SCENECUT" != off ]]; then
    BND=$(dirname "$OUT")/bounds_${TAG}_${TARGET}.json
    echo "== scene-cut detection (mode $SCENECUT)"
    $PY -I $T/scene.py "$GATESRC" --mode "$SCENECUT" --gop "$GOP" --out "$BND"
    # cuts = ALL segment-start frames (incl. 0) so the filter's segment index
    # matches the extractor's/allocation's (bisect over bounds incl. 0)
    CUTSUF=$(python3 -I -c "
import json
b=json.load(open('$BND'))['bounds']
print((':cuts=' + ','.join(map(str,b)).replace(',','\\\\,')) if b else '')")
    FKOPT=$(python3 -I -c "
import json
d=json.load(open('$BND'))
print(('-force_key_frames ' + ','.join('%.4f'%(f/d['fps']) for f in d['keyframe_frames'])) if d['keyframe_frames'] else '')")
fi

# codec defaults: preset, actuator slope, model grid floor, qp_probe wiring
if [[ "$PRESET" == auto ]]; then
    case "$CODEC" in *nvenc*) PRESET=p4;; libsvtav1) PRESET=8;; *) PRESET=medium;; esac; fi
if [[ "$KAPPA" == auto ]]; then
    # offsets move bits at 1/kappa of the model's crf slope; SVT-AV1 segment QP
    # offsets are ~7x flatter than crf (measured 1.1%/unit vs 7.6%/unit on sh4)
    if [[ "$CODEC" == libsvtav1 ]]; then KAPPA=7.0; else KAPPA=1.0; fi; fi
if [[ "$KAPPA" != 1.0 ]]; then GRIDSTEP=$(python3 -I -c "print(0.5*$KAPPA)"); else GRIDSTEP=0.5; fi
# ^ allocation grid step in crf units: with a flat actuator (kappa>1) a 0.5-crf
# spread divides by kappa into sub-unit offsets that the adapters' lrint()
# collapses to zero (measured: AV1 one-pass offsets -> [1,0,...,0]). Stepping
# the grid by kappa*0.5 keeps offsets on integer actuator units.
if [[ "$GRIDF" == auto ]]; then
    if [[ "$CODEC" == libsvtav1 ]]; then GRIDF=18; else GRIDF=18; fi; fi
ROIFLAG=""; CRFOPT="-crf"
if [[ "$CODEC" == *nvenc* ]]; then CRFOPT="-qp"; fi
if [[ "$CODEC" == libsvtav1 ]]; then ROIFLAG="-roi_side 1"; fi

echo "== features ($TAG, gop $GOP${BND:+, scene segments})"
nice -n 10 $PY -I $T/extract_features.py "$GATESRC" $GOP --out "$FEAT" \
    --stats-log $(dirname "$OUT")/stats_${TAG}.log ${BND:+--bounds "$BND"}

# Model availability (PRD 19/13.2): invalid/unavailable model -> deterministic
# fallback: heuristic (uniform allocation, actuator stays wired) | encoder_default
# (plain encode, no control) | error (fail). Strict mode forbids fallback.
FB=ok
if ! $PY -I -c "import joblib; joblib.load('$MODEL')" 2>/dev/null; then
    if [ "$STRICT" = 1 ] || [ "$FALLBACK" = error ]; then
        echo "model unavailable/invalid: $MODEL — strict mode / fallback=error: refusing to pretend" >&2
        exit 3; fi
    FB=$FALLBACK
    echo "== model unavailable -> fallback=$FB (uniform allocation, no model inference)"
    [ "$BASE" = auto ] && BASE=23
fi

if [[ "$BASE" == auto && "$FB" == ok ]]; then
    echo "== base crf auto-match (model-predicted total = ${TARGET} kbps)"
    # search floor = bottom of the codec's TRAINED band (pinning above it starves
    # high targets; measured: sh4-action@720p/4000k needed qp ~11, floor was 12)
    case "$CODEC" in
        *nvenc*)   SF=8.0 ;;   # dataset4k_nvenc(_low): qp 8-42
        libsvtav1) SF=10.0 ;;  # dataset4k_av1 + _low: crf 10-52
        libx265)   if [ -n "$SCALE" ]; then SF=14.0; else SF=18.0; fi ;;  # 4K: dataset4k_x265 crf 14-40; 1080p: dataset265 crf 18-36
        *)         SF=12.0 ;;  # dataset4k / model_4k720: crf 12-38
    esac
    BASE=$($PY -I -c "
import json,sys,numpy as np,joblib
sys.path.insert(0,'$T'); import fvec
M=joblib.load('$MODEL')['models']
feats=json.load(open('$FEAT'))['gops']; nf=json.load(open('$FEAT'))['frames']
dur=nf/25.0  # video frames / fps: container duration can follow a longer audio stream
tgt=$TARGET*1000/8*dur
best,min_d=None,1e30
for c in np.arange($SF,44.0,0.5):
    # segment lengths from features (scene-aware variable GOPs; fixed gop default)
    t=sum(max(np.exp(M['bits'].predict(np.array([fvec.gop_x(c,g)]))[0])*g.get('len',$GOP),1.0) for g in feats)
    d=abs(t-tgt)
    if d<min_d: best,min_d=c,d
print(best)")
fi
echo "base crf = $BASE, actuator kappa = $KAPPA, preset = $PRESET"

if [ "$FB" = ok ]; then
    echo "== allocation (one-pass, Lagrangian over learned curves)"
    $PY -I $T/allocate.py "$FEAT" --model "$MODEL" --target-kbps $TARGET --fps 25 \
        --base-crf "$BASE" --gop $GOP --objective "$OBJ" --p05-weight "$P05W" \
        --grid-floor "$GRIDF" --grid-step "$GRIDSTEP" --actuator-kappa "$KAPPA" --out "$OFFJSON" > /dev/null
else
    echo "== allocation: fallback=$FB (uniform offsets, zero-mean by construction)"
    $PY -I -c "
import json
n=len(json.load(open('$FEAT'))['gops'])
json.dump({'offsets':[0.0]*n,'crfs':[float('$BASE')]*n,'pred_bits_total':0}, open('$OFFJSON','w'), indent=1)"
fi

VBVOPT=""; LEVELOPT="$CRFOPT $BASE"
if [[ -n "$MAXRATE" && "$FB" == ok ]]; then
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

VF="-vf ${VFSCALE}qp_probe=gop=$GOP:offsets=$OFF$CUTSUF"
if [ "$FB" = encoder_default ]; then   # plain encode, no control (scale kept if set)
    VF=""; [ -n "$VFSCALE" ] && VF="-vf ${VFSCALE%,}"; fi
LOGL=warning; [ "$STRICT" = 1 ] && LOGL=info
echo "== encode (1 pass, applied offsets: $OFF)"
$FF -y -hide_banner -loglevel "$LOGL" -i "$SRC" -c:v "$CODEC" -preset "$PRESET" \
    $ROIFLAG $LEVELOPT $VBVOPT $FKOPT $VF -an "$OUT" 2>"$REPORT.enc.log"
grep -ci "vbv\|underflow\|overflow" "$REPORT.enc.log" > "$REPORT.vbvwarn" || true

# Media correctness (PRD 20/10): frames preserved, clean decode pass, monotone
# PTS, no drop gaps, geometry match. Strict mode fails on any violation.
$PY -I $T/verify_media.py "$GATESRC" "$OUT" --enc-log "$REPORT.enc.log" \
    --json "$REPORT.media.json" || {
    [ "$STRICT" = 1 ] && { echo "strict mode: media-correctness violation (see $REPORT.media.json) — failing" >&2; exit 5; }
    true; }

# Mux-side CBR (backlog 3): strict-bitrate MPEG-TS container via -muxrate null
# padding. The muxer paces by ESTIMATE, not clock — measured (tools/ts_arrival.py):
# padding clumps at big margins (up to 6.7s without nulls at +12%), while tight
# margins (1-2%) spread nulls per-packet; decoder-buffer oscillation tracks
# encoder vbv-bufsize (2M->8M: 279->521kB), not the muxrate. Rule: muxrate =
# target + 1..2% and size the decoder buffer for bufsize + ~1MB.
if [ -n "$MUXRATE" ]; then
    TSOUT="${OUT%.*}.ts"
    $FF -y -hide_banner -loglevel error -i "$OUT" -c copy -f mpegts \
        -muxrate "${MUXRATE}k" "$TSOUT" 2>"$REPORT.mux.log" || \
        echo "WARN: TS mux failed (see $REPORT.mux.log)" >&2
    [ -f "$TSOUT" ] && $PY -I $T/ts_arrival.py "$TSOUT" --muxrate $((MUXRATE*1000)) \
        --json "$REPORT.mux.json" >/dev/null || true
fi

# Strict mode (PRD acceptance 8): verify the control REACHED the encoder with a
# dedicated PROBE encode: alternating +/-AMP actuator offsets vs a zero-offset
# baseline, then correlate per-GOP log bit-ratios with the probe pattern. The
# product encode's own offsets are often small (flat-slope actuators quantize
# them to ~0; AV1 measured 1.1%/unit vs 1-3% cross-GOP coupling noise at gop=48
# — inseparable), so verification uses a strong pattern on the SAME wiring:
# AMP=3 for 1:1 actuators (x264/x265: ~18% bits), AMP=4 for flat ones (AV1).
# A codec without an ROI adapter leaves per-GOP bits flat -> corr ~ 0 -> strict
# mode FAILS instead of pretending.
APPLIED=na
if [ "$STRICT" = 1 ] && [ "$FB" = ok ]; then
    AMP=3; [ "$KAPPA" != 1.0 ] && AMP=4
    SB="$OUT.strictbase.mp4"; PB="$OUT.strictprobe.mp4"
    ZOFF=$(python3 -I -c "
import json; n=len(json.load(open('$OFFJSON'))['offsets'])
print(','.join(['0.0']*n).replace(',','\\\\,'))")
    POFF=$(python3 -I -c "
import json; n=len(json.load(open('$OFFJSON'))['offsets'])
print(','.join('$AMP.0' if i%2==0 else '-$AMP.0' for i in range(n)).replace(',','\\\\,'))")
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v "$CODEC" -preset "$PRESET" \
        $ROIFLAG $LEVELOPT $VBVOPT $FKOPT -vf "${VFSCALE}qp_probe=gop=$GOP:offsets=$ZOFF$CUTSUF" -an "$SB" 2>/dev/null
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v "$CODEC" -preset "$PRESET" \
        $ROIFLAG $LEVELOPT $VBVOPT $FKOPT -vf "${VFSCALE}qp_probe=gop=$GOP:offsets=$POFF$CUTSUF" -an "$PB" 2>/dev/null
    APPLIED=$($PY -I -c "
import subprocess, os, json, bisect, numpy as np
FP='$F/ffprobe_g'; env=dict(os.environ, LD_LIBRARY_PATH='$LD_LIBRARY_PATH')
BND='$BND'; bounds=json.load(open(BND))['bounds'] if BND else None
def seg_of(i): return max(0,bisect.bisect_right(bounds,i)-1) if bounds else i//$GOP
def gopbits(f):
    out=subprocess.check_output([FP,'-v','quiet','-select_streams','v:0',
        '-show_entries','packet=pts,size','-of','csv=p=0',f],text=True,env=env)
    rows=sorted((l.split(',') for l in out.strip().splitlines() if l.strip()), key=lambda r: float(r[0]))
    g={}
    for i,(_,s) in enumerate(rows): g.setdefault(seg_of(i),[]).append(int(s))
    return [sum(v) for v in dict(sorted(g.items())).values()]
a=gopbits('$PB'); b=gopbits('$SB')
n=min(len(a), len(b))
if n < 4: print('na'); raise SystemExit
lr=np.log(np.array(b[:n],dtype=float)/np.array(a[:n],dtype=float))
pat=np.array([$AMP.0 if i%2==0 else -$AMP.0 for i in range(n)])
c=np.corrcoef(lr, pat)[0,1]
print('yes' if c>0.4 else 'no')")
    if [ "$APPLIED" != yes ]; then
        echo "strict mode: per-GOP control probe has NO measurable effect on '$CODEC' output (no ROI adapter?) — failing, not pretending" >&2
        exit 4; fi
fi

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
import bisect
BND="$BND"; bounds=json.load(open(BND))["bounds"] if BND else None
def seg_of(i): return max(0,bisect.bisect_right(bounds,i)-1) if bounds else i//$GOP
meas={}
for i,(_,s) in enumerate(rows): meas.setdefault(seg_of(i),[]).append(int(s))
meas={g:sum(v) for g,v in meas.items()}
d=json.load(open("$OFFJSON"))
feats=json.load(open("$FEAT"))["gops"]
crfs=[float("$BASE")+o*float("$KAPPA") for o in d["offsets"]]
if "$FB" == "ok":
    M=joblib.load("$MODEL")["models"]
    pred=[float(max(np.exp(M["bits"].predict(np.array([fvec.gop_x(c,g)]))[0])*$GOP,1.0)) for c,g in zip(crfs,feats)]
else:
    pred=[0.0]*len(d["offsets"])   # fallback: no model, no prediction
rep={"src":"$SRC","codec":"$CODEC","preset":"$PRESET","base_crf":float("$BASE"),
     "kappa":float("$KAPPA"),"gop":$GOP,"target_kbps":$TARGET,"objective":"$OBJ",
     "fallback":"$FB","controls_applied":"$APPLIED",
     "p05_weight":$P05W,"measured_kbps":kbps,"pred_kbps":round(sum(pred)*8/dur/1000,1),
     "offsets_requested":d["offsets"],"offsets_applied":d.get("offsets_vbv",d["offsets"]),
     "crfs_effective":[round(c,2) for c in crfs],
     "pred_bits_gop":[round(p) for p in pred],
     "meas_bits_gop":[meas.get(i) for i in range(len(pred))]}
try:
    rep["media"]=json.load(open("$REPORT.media.json"))
except Exception:
    pass
if "$MUXRATE":
    try:
        rep["mux"]=json.load(open("$REPORT.mux.json"))
        m=rep["mux"]
        if kbps >= float("$MUXRATE")*0.99:
            m["oversubscribed"]=True
            print(f"WARNING: measured {kbps} kbps >= muxrate $MUXRATE kbps — TS "
                  f"CANNOT be constant-rate (no null padding possible, buffer "
                  f"osc {m['occ_osc_kB']}kB). Use --muxrate >= {int(kbps*1.02)}.")
        else:
            print(f"mux TS @ {m['muxrate_kbps']}k: buffer osc {m['occ_osc_kB']}kB, "
                  f"ES p99 {m['es_kbps_p99']}k, null gap max {m.get('null_gap_pkts_max',0)}pk")
    except Exception:
        pass
if "$BND":
    b=json.load(open("$BND"))
    rep["scene_cut"]={"mode":b["mode"],"bounds":b["bounds"],"segments":b["segments"],
                      "cuts":[(c["frame"],c["score"],c["kind"]) for c in b["cuts"]]}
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
