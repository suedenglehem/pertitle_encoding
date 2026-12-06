#!/usr/bin/env bash
# Actuator-at-iso for x265 + SVT-AV1: offsets are x264-scale (±25); scale by 0.5
# (x265/AV1 QP sensitivity ~6/ctave vs x264 crf ~3.2), calibrate base QP to land
# on 619.5 kbps via measured-size loop (qp += 6*log2(kbps/target)).
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g; FP=$F/ffprobe_g
W=/dd2/andrei/pertitle/phase1
SRC=$W/clip2.mp4; TGT=619.5; GOP=48
cd "$W"
kbps() { local b d; b=$($FP -v quiet -show_entries format=size -of csv=p=0 "$1"); d=$($FP -v quiet -show_entries format=duration -of csv=p=0 "$1"); python3 -I -c "print(round($b*8/$d/1000,1))"; }
vmaf() { $FF -y -hide_banner -loglevel warning -i "$SRC" -i "$1" -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$2" -f null - 2>/dev/null; }

gen_qpfiles() {  # $1 = base x265 qp, $2 = base svt qp
python3 -I - "$1" "$2" <<'EOF'
import json,sys
o=json.load(open("offsets_codec619.json"))["offsets"]
bx,bs=int(sys.argv[1]),int(sys.argv[2]); n=750; g=48
o=[x*0.5 for x in o]
with open("qpfile_x265.txt","w") as f:
    for i in range(n):
        f.write(f"frame {i} {int(max(0,min(51,bx+o[i//g])))} P\n")
with open("qpf_svt.txt","w") as f:
    for i in range(n):
        f.write(f"Frame {i} {int(max(0,min(63,bs+o[i//g])))}\n")
EOF
}

run_x265() {  # base_qp, iters
  local qp=$1
  for it in 1 2 3; do
    gen_qpfiles $qp 0
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libx265 -preset medium \
        -x265-params "qpfile=$W/qpfile_x265.txt" -an x265_opt.mp4
    k=$(kbps x265_opt.mp4)
    echo "x265 iter$it base_qp=$qp -> $k kbps"
    qp=$(python3 -I -c "print(int(max(20,min(51,$qp+round(6*__import__('math').log2($k/$TGT))))))")
    if python3 -I -c "exit(0 if abs($k-$TGT)/$TGT<0.02 else 1)"; then break; fi
  done
  vmaf x265_opt.mp4 vmaf_x265_opt.json
}
run_svt() {
  local qp=$1
  for it in 1 2 3; do
    gen_qpfiles 48 $qp
    $FF -y -hide_banner -loglevel warning -i "$SRC" -c:v libsvtav1 -preset 8 \
        -svtav1-params "qpf=$W/qpf_svt.txt" -an av1_opt.mp4
    k=$(kbps av1_opt.mp4)
    echo "av1 iter$it base_qp=$qp -> $k kbps"
    qp=$(python3 -I -c "print(int(max(20,min(60,$qp+round(6*__import__('math').log2($k/$TGT))))))")
    if python3 -I -c "exit(0 if abs($k-$TGT)/$TGT<0.02 else 1)"; then break; fi
  done
  vmaf av1_opt.mp4 vmaf_av1_opt.json
}
run_x265 48
run_svt 50
echo ACT2_OK
