#!/usr/bin/env bash
# Codec ladder test (user ask: h265 + av1 CPU, nvenc done separately).
# clip2 @ 619.5 kbps: x265 2-pass ABR baseline vs x265 1-pass qpfile actuator;
# SVT-AV1 2-pass ABR baseline vs SVT-AV1 1-pass qpf actuator. Offsets from the
# x264-trained model allocation (cross-codec transfer test).
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g; FP=$F/ffprobe_g
T=/dd2/andrei/pertitle/tools; W=/dd2/andrei/pertitle/phase1
PY=/dd2/andrei/pertitle/.venv/bin/python
SRC=$W/clip2.mp4; TGT=619.5; GOP=48
cd "$W"

kbps() { local b d; b=$($FP -v quiet -show_entries format=size -of csv=p=0 "$1"); d=$($FP -v quiet -show_entries format=duration -of csv=p=0 "$1"); python3 -I -c "print(round($b*8/$d/1000,1))"; }
vmaf() { $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$1" -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$2" -f null - 2>/dev/null; }

# 1) fresh offsets for 619.5k from x264 model c1345678
$PY -I $T/allocate.py $W/features_clip2.json --model /dd2/andrei/pertitle/models/model_c1345678.joblib \
    --target-kbps $TGT --p05-weight 1.0 --objective log --base-crf 42 --gop $GOP \
    --out $W/offsets_codec619.json > /dev/null

# 2) qpfile (x265: frame N QP type) + qpf (SVT: Frame POC QP)
$PY -I - <<EOF
import json
o=json.load(open("$W/offsets_codec619.json"))["offsets"]
n=750; g=$GOP
base_x265=51; base_svt=48
with open("$W/qpfile_x265.txt","w") as f:
    for i in range(n):
        qp=int(max(0,min(51,base_x265+o[i//g])))
        f.write(f"frame {i} {qp} P\n")
with open("$W/qpf_svt.txt","w") as f:
    for i in range(n):
        qp=int(max(0,min(63,base_svt+o[i//g])))
        f.write(f"Frame {i} {qp}\n")
print("offsets:",o)
EOF

echo "== x265 2-pass ABR ${TGT}k"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx265 -preset medium \
    -b:v ${TGT}k -pass 1 -an -f null /dev/null
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx265 -preset medium \
    -b:v ${TGT}k -pass 2 -an x265_base.mp4
vmaf x265_base.mp4 vmaf_x265_base.json
echo "x265_base: $(kbps x265_base.mp4) kbps"

echo "== x265 qpfile actuator (base qp 51)"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx265 -preset medium \
    -x265-params "qpfile=$W/qpfile_x265.txt" -an x265_opt.mp4
vmaf x265_opt.mp4 vmaf_x265_opt.json
echo "x265_opt: $(kbps x265_opt.mp4) kbps"

echo "== SVT-AV1 2-pass ABR ${TGT}k (preset 8, CPU)"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libsvtav1 -preset 8 \
    -b:v ${TGT}k -pass 1 -an -f null /dev/null
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libsvtav1 -preset 8 \
    -b:v ${TGT}k -pass 2 -an av1_base.mp4
vmaf av1_base.mp4 vmaf_av1_base.json
echo "av1_base: $(kbps av1_base.mp4) kbps"

echo "== SVT-AV1 qpf actuator (base qp 48)"
$FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libsvtav1 -preset 8 \
    -svtav1-params "qpf=$W/qpf_svt.txt" -an av1_opt.mp4
vmaf av1_opt.mp4 vmaf_av1_opt.json
echo "av1_opt: $(kbps av1_opt.mp4) kbps"

echo CODEC_TEST_OK
