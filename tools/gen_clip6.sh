#!/usr/bin/env bash
# clip6: fills the low-complexity aliasing band (cpx 40-150, dark, sat~0)
# with the CONTRAST pair the model needs: static-low-cpx (high VMAF ceiling)
# vs fine-grained-noise-low-cpx (low ceiling). 6 scenes x 5s @25fps = 750f.
set -euo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF=$F/ffmpeg_g
W=/dd2/andrei/pertitle/phase1
D=5
cd "$W"
# NOISY = noise filter with flags=t (TEMPORAL; default is static grain;
# 'a' flag doesn't exist in 9.1; cellauto scroll=false dies to black,
# scroll=true is a near-static scrolling band). Blockified via nearest scale.
S1="nullsrc=s=320x180:r=25:d=$D,noise=alls=100:allf=t,scale=1280:720:flags=neighbor,eq=brightness=-0.35"
S2="nullsrc=s=320x180:r=25:d=$D,noise=alls=60:allf=t,scale=1280:720:flags=neighbor,eq=brightness=-0.4"
S3="life=s=160x90:mold=10:rule=B3/S2345:r=25,scale=1280:720:flags=neighbor,eq=brightness=-0.4"
S4="nullsrc=s=1280x720:r=25:d=$D,noise=alls=100:allf=t,eq=brightness=-0.3"
S5="gradients=s=320x180:c0=0x202020:c1=0x404040:speed=0:r=25:d=$D,noise=alls=25,scale=1280:720:flags=neighbor"
S6="nullsrc=s=640x360:r=25:d=$D,noise=alls=100:allf=t,scale=1280:720:flags=neighbor,eq=brightness=-0.2"
$FF -y -hide_banner -loglevel warning \
    -f lavfi -t $D -i "$S1" -f lavfi -t $D -i "$S2" -f lavfi -t $D -i "$S3" \
    -f lavfi -t $D -i "$S4" -f lavfi -t $D -i "$S5" -f lavfi -t $D -i "$S6" \
    -filter_complex "[0][1][2][3][4][5]concat=n=6:v=1:a=0,scale=1280:720,format=yuv420p" \
    -c:v libx264 -preset medium -crf 10 -an clip6.mp4
echo "clip6.mp4 written"
