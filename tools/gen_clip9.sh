#!/usr/bin/env bash
# clip9: STRUCTURED high-cpx grayscale (sat=0) content with steep vmaf-vs-bitrate
# curves (the regime clip2-GOP7 lives in: vmaf climbs 48->75 across crf34-38).
# Dense cellauto/life texture, fine grain over gradients, mandelbrot detail.
# 6 scenes x 5s, grayscale via eq=saturation=0.
set -euo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
W=/dd2/andrei/pertitle/phase1
D=5
cd "$W"
S1="cellauto=s=320x180:ratio=0.85:rule=30:r=25:scroll=true,scale=1280:720:flags=neighbor,eq=saturation=0"
S2="cellauto=s=320x180:ratio=0.75:rule=90:r=25:scroll=true,scale=1280:720:flags=neighbor,eq=saturation=0:brightness=-0.15"
S3="life=s=320x180:mold=100:rule=B5678/S12345678:r=25,scale=1280:720:flags=neighbor,eq=saturation=0"
S4="gradients=s=640x360:c0=0x202020:c1=0x909090:speed=0.5:r=25:d=$D,noise=alls=30,scale=1280:720:flags=neighbor,eq=saturation=0"
S5="mandelbrot=s=640x360:r=25,noise=alls=15,scale=1280:720:flags=neighbor,eq=saturation=0"
S6="cellauto=s=320x180:ratio=0.6:rule=126:r=25:scroll=true,scale=1280:720:flags=neighbor,eq=saturation=0:brightness=0.15,noise=alls=20"
$FF -y -hide_banner -loglevel warning \
    -f lavfi -t $D -i "$S1" -f lavfi -t $D -i "$S2" -f lavfi -t $D -i "$S3" \
    -f lavfi -t $D -i "$S4" -f lavfi -t $D -i "$S5" -f lavfi -t $D -i "$S6" \
    -filter_complex "[0][1][2][3][4][5]concat=n=6:v=1:a=0,scale=1280:720,format=yuv420p" \
    -c:v libx264 -preset medium -crf 10 -an clip9.mp4
echo "clip9.mp4 written"
