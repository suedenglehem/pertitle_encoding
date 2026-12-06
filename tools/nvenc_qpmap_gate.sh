#!/usr/bin/env bash
# NVENC actuator gate: qp_probe side data -> h264_nvenc qpmap -> per-GOP bit control.
# Evidence: hot GOPs (positive QP delta) must use markedly fewer bits than base GOPs.
set -euo pipefail

F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
FP=$F/ffprobe_g
W=/dd2/andrei/pertitle/phase1
SRC=${1:-$W/clip.mp4}
GOP=25
N=150

cd "$W"

echo "== control OFF (qpmap 0): uniform QP"
$FF -y -hide_banner -loglevel warning -i "$SRC" -frames:v $N \
    -c:v h264_nvenc -preset p2 -rc constqp -qp 28 -qpmap 0 -an nvenc_off.mp4

echo "== control ON (qpmap 1): +12 QP on odd GOPs"
$FF -y -hide_banner -loglevel warning -i "$SRC" -frames:v $N \
    -c:v h264_nvenc -preset p2 -rc constqp -qp 28 -qpmap 1 \
    -vf "qp_probe=gop=$GOP:offsets=0\,12" -an nvenc_on.mp4

bits() {
    $FP -v quiet -select_streams v:0 -show_entries packet=pts,size -of csv=p=0 "$1" |
    sort -t, -k1,1n | cut -d, -f2 |
    awk -v g=$GOP '{ i=int(NR-1)/g; s[i]+=$1 } END { for (k=0;k<=i;k++) printf "%d:%d ", k, s[k]; print "" }'
}
echo "off: $(bits nvenc_off.mp4)"
echo "on : $(bits nvenc_on.mp4)"
