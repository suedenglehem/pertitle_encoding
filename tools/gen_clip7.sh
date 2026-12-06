#!/usr/bin/env bash
# clip7: fills the DARK STATIC TEXTURE cell (yavg 15-40, static, fine+blocky)
# whose true bits are 10-20x lower than the bright-noise neighbors at equal
# cpx/ratio. Static noise = default noise filter (no allf=t). 6 scenes x 5s.
set -euo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
W=/dd2/andrei/pertitle/phase1
D=5
cd "$W"
S1="gradients=s=320x180:c0=0x101010:c1=0x303030:speed=0:r=25:d=$D,noise=alls=40,scale=1280:720:flags=neighbor"
S2="cellauto=s=160x90:ratio=0.5:rule=126/549:r=25,scale=1280:720:flags=neighbor,eq=brightness=-0.5"
S3="life=s=160x90:mold=10:rule=B3/S2345:r=25,scale=1280:720:flags=neighbor,eq=brightness=-0.45"
S4="nullsrc=s=320x180:r=25:d=$D,noise=alls=80,scale=1280:720:flags=neighbor,eq=brightness=-0.45"
S5="gradients=s=320x180:c0=0x151515:c1=0x353535:speed=1:r=25:d=$D,noise=alls=30,scale=1280:720:flags=neighbor"
S6="nullsrc=s=640x360:r=25:d=$D,noise=alls=100,scale=1280:720:flags=neighbor,eq=brightness=-0.5"
$FF -y -hide_banner -loglevel warning \
    -f lavfi -t $D -i "$S1" -f lavfi -t $D -i "$S2" -f lavfi -t $D -i "$S3" \
    -f lavfi -t $D -i "$S4" -f lavfi -t $D -i "$S5" -f lavfi -t $D -i "$S6" \
    -filter_complex "[0][1][2][3][4][5]concat=n=6:v=1:a=0,scale=1280:720,format=yuv420p" \
    -c:v libx264 -preset medium -crf 10 -an clip7.mp4
echo "clip7.mp4 written"
