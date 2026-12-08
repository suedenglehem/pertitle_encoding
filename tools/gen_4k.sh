#!/usr/bin/env bash
# 4K-extension corpus (task: >=2048p sources 10-100 Mbps -> 720p 1-3 Mbps outputs).
# Stage 1: 4K source clips -> phase1_4k/ (real broadcast cuts via -c copy, movie
#          scenes via -c copy, synthetic patterns re-encoded ~45 Mbps).
# Stage 2: 720p work copies -> phase1_4k720/ (fps=25, area scale, yuv420p, crf8).
# Stage 3: CRF-band probe on 3 clips to find the crf range covering 1-3 Mbps @720p.
# Sources read-only; share /mnt/xtra mounted ro. All ffmpeg nice +10.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF="nice -n 10 $F/ffmpeg_g"
FP="nice -n 10 $F/ffprobe_g"
W=/dd2/andrei/pertitle/phase1_4k
W2=/dd2/andrei/pertitle/phase1_4k720
mkdir -p "$W" "$W2"
MOVIE="/mnt/xtra/video/Color Out Of Space (2019) [2160p] [4K] [BluRay] [5.1] [YTS.MX]/Color.Out.Of.Space.2019.2160p.4K.BluRay.x265.10bit.AAC5.1-[YTS.MX].mkv"
TNT26="/dd2/andrei/claude/tsduck/files/streams/france-dttv/tnt-uhf26-514MHz-2019-01-22.ts"
TNT24="/dd2/andrei/claude/tsduck/files/streams/france-dvbt2-uhd/tnt-paris-uhf-24.ts"

cut() { # cut TAG SS SRC — stream-copy 30 s window (real source bitrate preserved)
    local tag=$1 ss=$2 src=$3
    [ -s "$W/$tag.mp4" ] && return 0
    $FF -y -hide_banner -loglevel error -nostdin -ss "$ss" -t 30 -i "$src" \
        -map 0:v:0 -c copy -an "$W/$tag.mp4" </dev/null
}
cutre() { # cutre TAG SS SRC — decode-seek 30 s, x264 crf10 4K@25 (keyframe-clean:
          # mid-GOP stream copies of the TNT mux left 35 corrupted head frames)
    local tag=$1 ss=$2 src=$3
    [ -s "$W/$tag.mp4" ] && return 0
    $FF -y -hide_banner -loglevel error -nostdin -ss "$ss" -t 30 -i "$src" -map 0:v:0 \
        -vf "fps=25,format=yuv420p" -c:v libx264 -preset fast -crf 10 -an "$W/$tag.mp4" </dev/null
}

echo "=== stage 1: 4K source cuts ==="
cutre uhd1 3600  "$TNT26"  # 20.6 Mbps TNT UHD broadcast (in regime), crf10 re-cut
cutre uhd2 21600 "$TNT26"
cutre uhd3 50400 "$TNT26"
cutre uhd4 79200 "$TNT26"
cut uhd5 1     "$TNT24"   # 33.2 Mbps separate UHD mux — copy decodes clean
cut co1  1800  "$MOVIE"   # 6.4 Mbps WEB-DL 4K — REAL but out-of-regime bitrate
cut co2  3300  "$MOVIE"
cut co3  5400  "$MOVIE"

echo "=== stage 1b: synthetic 4K @25fps, ~45 Mbps sources ==="
syn() { # syn TAG VF
    local tag=$1 vf=$2
    [ -s "$W/$tag.mp4" ] && return 0
    $FF -y -hide_banner -loglevel error -nostdin \
        -f lavfi -i "$vf" -t 30 -r 25 \
        -c:v libx264 -preset fast -b:v 45M -maxrate 60M -bufsize 90M \
        -pix_fmt yuv420p -an "$W/$tag.mp4" </dev/null
}
syn sy1 "gradients=s=3840x2160:c0=black:c1=gray:d=32:speed=0.02,noise=alls=24:allf=t+u,format=yuv420p"
syn sy2 "testsrc2=s=3840x2160:r=25"
syn sy4 "gradients=s=3840x2160:c0=green:c1=blue:d=32:speed=0.002,drawbox=x=1200:y=800:w=1400:h=600:c=gray:t=fill,eq=contrast=1.2,format=yuv420p"
# sy3: scene-cut montage — 5 different 6 s segments, concat
if [ ! -s "$W/sy3.mp4" ]; then
    : > "$W/sy3_list.txt"
    declare -a SEGS=("mandelbrot=s=1920x1080:r=25" "smptebars=s=3840x2160:r=25"
                     "testsrc2=s=3840x2160:r=25" "cellauto=s=3840x2160:r=25"
                     "life=s=3840x2160:r=25:mold=10:life_color=green:death_color=red:ratio=0.1")
    i=0; rm -f "$W"/sy3seg_*.mp4
    for v in "${SEGS[@]}"; do
        $FF -y -hide_banner -loglevel error -nostdin -f lavfi -i "$v" -t 6 -r 25 \
            -vf "scale=3840:2160:flags=area,format=yuv420p" \
            -c:v libx264 -preset fast -b:v 45M -maxrate 60M -bufsize 90M -an \
            "$W/sy3seg_$i.mp4" </dev/null || { echo "seg FAIL: $v"; exit 1; }
        echo "file '$W/sy3seg_$i.mp4'" >> "$W/sy3_list.txt"; i=$((i + 1))
    done
    $FF -y -hide_banner -loglevel error -nostdin -f concat -safe 0 -i "$W/sy3_list.txt" \
        -c copy "$W/sy3.mp4" </dev/null
fi

echo "=== source bitrates (regime check: 10-100 Mbps) ==="
for f in "$W"/uhd?.mp4 "$W"/co?.mp4 "$W"/sy?.mp4; do
    [ -s "$f" ] || continue
    b=$($FP -v quiet -show_entries format=bit_rate -of csv=p=0 "$f")
    echo "$(basename "$f"): $(( ${b:-0} / 1000 )) kbps"
done

echo "=== stage 2: 720p work copies (fps=25, crf8 near-lossless intermediate) ==="
ls "$W"/uhd?.mp4 "$W"/co?.mp4 "$W"/sy?.mp4 2>/dev/null | while read -r f; do
    t=$(basename "$f" .mp4)
    [ -s "$W2/$t.mp4" ] && { echo "$t done"; continue; }
    echo "$t"
done | xargs -P3 -I{} bash -c "$FF -y -hide_banner -loglevel error -nostdin -i '$W/{}.mp4' \
    -vf 'fps=25,scale=1280:720:flags=area,format=yuv420p' -c:v libx264 -preset medium \
    -crf 8 -an '$W2/{}.mp4' </dev/null && echo 'work {} ok'"

echo "=== stage 3: crf band probe (1-3 Mbps target) on uhd1 co1 sy1 ==="
for t in uhd1 co1 sy1; do
    for c in 24 26 28 30 32 34 36 38 40 42; do
        $FF -y -hide_banner -loglevel error -nostdin -i "$W2/$t.mp4" -c:v libx264 \
            -preset medium -crf "$c" -an /tmp/probe_$t.mp4 </dev/null
        k=$(stat -c %s /tmp/probe_$t.mp4 | awk '{print int($1*8/30/1000)}')
        echo "PROBE $t crf$c ${k}k"
    done
done
echo GEN_4K_OK
