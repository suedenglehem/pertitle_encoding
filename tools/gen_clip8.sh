#!/usr/bin/env bash
# clip8: high-cpx GRAYSCALE noise (the clip2-GOP7 cell: cpx 300-400, sat~0,
# high bits at all crfs). 1px grain at native res = max cpx; 2px variants via
# half-res upscale. Brightness spread. 6 scenes x 5s.
set -euo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
W=/dd2/andrei/pertitle/phase1
D=5
cd "$W"
S1="nullsrc=s=1280x720:r=25:d=$D,noise=alls=100,eq=saturation=0"
S2="nullsrc=s=1280x720:r=25:d=$D,noise=alls=80,eq=saturation=0:brightness=-0.2"
S3="nullsrc=s=640x360:r=25:d=$D,noise=alls=100,scale=1280:720:flags=neighbor,eq=saturation=0"
S4="nullsrc=s=640x360:r=25:d=$D,noise=alls=100,scale=1280:720:flags=neighbor,eq=saturation=0:brightness=0.25"
S5="nullsrc=s=1280x720:r=25:d=$D,noise=alls=100:allf=t,eq=saturation=0"
S6="nullsrc=s=640x360:r=25:d=$D,noise=alls=60:allf=t,scale=1280:720:flags=neighbor,eq=saturation=0"
$FF -y -hide_banner -loglevel warning \
    -f lavfi -t $D -i "$S1" -f lavfi -t $D -i "$S2" -f lavfi -t $D -i "$S3" \
    -f lavfi -t $D -i "$S4" -f lavfi -t $D -i "$S5" -f lavfi -t $D -i "$S6" \
    -filter_complex "[0][1][2][3][4][5]concat=n=6:v=1:a=0,scale=1280:720,format=yuv420p" \
    -c:v libx264 -preset medium -crf 10 -an clip8.mp4
echo "clip8.mp4 written"
