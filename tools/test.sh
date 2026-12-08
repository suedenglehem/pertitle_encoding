#!/usr/bin/env bash
# test.sh — one-command A/B: same source trim encoded TWICE.
#   OUT1 = plain 2-pass ABR encode (no optimisation)
#   OUT2 = per-GOP optimizer (tools/optimize.sh, qp_probe actuator)
# Both arms see a byte-identical near-lossless (x264 crf8) pre-cut of
# --tbeg/--duration, so the A/B is fair regardless of source container.
#
# Usage:
#   tools/test.sh --input-file SRC --output1 A.mp4 --output2 B.mp4 \
#                 --target-bitrate K (kbps, e.g. 2000 or 2M) \
#                 --target-resolution WxH (e.g. 1280x720) \
#                 (--h264 | --h265 | --av1) --tbeg SECONDS --duration SECONDS
#
# Notes:
#  - Downscale (and 25 fps normalization, product behavior) engages only when
#    the source is larger than --target-resolution; both arms get the identical
#    filter chain in that case. Upscale is never done.
#  - 4K->720p regime model exists for x264 only (model_4k720); downscaling
#    h265/av1 tests warn and use the HD-corpus model (documented gap).
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF="nice -n 10 $F/ffmpeg_g"
FP="nice -n 10 $F/ffprobe_g"
P=/dd2/andrei/pertitle
PY=$P/.venv/bin/python

SRC=""; OUT1=""; OUT2=""; TB=""; RES=""; CODEC=""; TBEG=""; DUR=""
while [ $# -gt 0 ]; do
    case $1 in
        --input-file)      SRC=$2; shift 2;;
        --output1)         OUT1=$2; shift 2;;
        --output2)         OUT2=$2; shift 2;;
        --target-bitrate)  TB=$2; shift 2;;
        --target-resolution) RES=$2; shift 2;;
        --h264)            CODEC=libx264; shift;;
        --h265)            CODEC=libx265; shift;;
        --av1)             CODEC=libsvtav1; shift;;
        --tbeg)            TBEG=$2; shift 2;;
        --duration)        DUR=$2; shift 2;;
        *) echo "unknown arg: $1" >&2; exit 2;;
    esac
done
err() { echo "test.sh: $*" >&2; exit 2; }
[ -n "$SRC" ] && [ -e "$SRC" ] || err "--input-file missing/unreadable"
[ -n "$OUT1" ] && [ -n "$OUT2" ] || err "--output1 and --output2 are required"
[ -n "$CODEC" ] || err "pick exactly one codec: --h264 | --h265 | --av1"
[ -n "$TBEG" ] || err "--tbeg (seconds) is required"
[ -n "$DUR" ] || err "--duration (seconds) is required"
case $TB in *M|*m) TB=$(( ${TB%[Mm]} * 1000 ));; esac
[[ "$TB" =~ ^[0-9]+$ ]] && [ "$TB" -gt 0 ] || err "--target-bitrate must be kbps (e.g. 2000) or NM (e.g. 2M)"
[[ "$RES" =~ ^[0-9]+x[0-9]+$ ]] || err "--target-resolution must be WxH (e.g. 1280x720)"
[[ "$TBEG" =~ ^[0-9.]+$ ]] && [[ "$DUR" =~ ^[0-9.]+$ ]] || err "--tbeg/--duration must be seconds (numeric)"
mkdir -p "$(dirname "$OUT1")" "$(dirname "$OUT2")" 2>/dev/null || true
{ [ -w "$(dirname "$OUT1")" ] && [ -w "$(dirname "$OUT2")" ]; } || err "output dir not writable"
abspath() { case $1 in /*) printf '%s\n' "$1";; *) printf '%s\n' "$PWD/$1";; esac; }
SRC=$(abspath "$SRC"); OUT1=$(abspath "$OUT1"); OUT2=$(abspath "$OUT2")

TW=${RES%x*}; TH=${RES#*x}
read -r SW SH < <($FP -v quiet -select_streams v:0 \
    -show_entries stream=width,height -of csv=p=0 "$SRC" | head -1 | tr ',' ' ')
[ -n "$SW" ] || err "no video stream in $SRC"

# --- model choice (codec x regime) -------------------------------------------
SCALEARG=(); VF=""
if [ "$SW" -gt "$TW" ] || [ "$SH" -gt "$TH" ]; then
    VF="-vf fps=25,scale=$TW:$TH:flags=area,format=yuv420p"
    SCALEARG=(--scale "${TW}x${TH}")
    if [ "$CODEC" = libx264 ]; then MODEL=$P/models/model_4k720.joblib
    else MODEL=$P/models/model_$([ "$CODEC" = libx265 ] && echo x265 || echo av1).joblib
         echo "NOTE: no 4K corpus for $CODEC — using HD model (rate landing less tight)" >&2
    fi
else
    [ "$CODEC" = libx264 ] && MODEL=$P/models/model_hd12.joblib || MODEL=$P/models/model_$([ "$CODEC" = libx265 ] && echo x265 || echo av1).joblib
    [ "$SW" -lt "$TW" ] || [ "$SH" -lt "$TH" ] && echo "NOTE: source ${SW}x${SH} smaller than target — encoding at source res (no upscale)" >&2
fi

# --- shared near-lossless pre-cut (fair A/B + seek correctness) --------------
INT=$(dirname "$OUT1")/.testsh_int_$$.mp4
WORK=$(mktemp -d /tmp/testsh_XXXXXX)
trap 'rm -f "$INT"; rm -rf "$WORK"' EXIT

echo "== pre-cut ${DUR}s from ${TBEG}s (x264 crf 8, keeps source res/fps)"
SS=(-ss "$TBEG"); [ "$TBEG" = 0 ] || [ "$TBEG" = 0.0 ] && SS=()
TT=(); [ "$DUR" = 0 ] || TT=(-t "$DUR")
$FF -y -hide_banner -loglevel error -nostdin ${SS[@]+"${SS[@]}"} -i "$SRC" ${TT[@]+"${TT[@]}"} \
    -map 0:v:0 -c:v libx264 -preset fast -crf 8 -pix_fmt yuv420p -an "$INT" </dev/null \
    || err "pre-cut failed"

# --- arm 1: plain 2-pass ABR (no optimisation) --------------------------------
echo "== arm 1: $CODEC 2-pass ABR @${TB}k -> $OUT1"
PRESET=medium; [ "$CODEC" = libsvtav1 ] && PRESET=8
$FF -y -hide_banner -loglevel error -nostdin -i "$INT" -c:v "$CODEC" -preset "$PRESET" \
    ${VF:+$VF} -b:v ${TB}k -pass 1 -passlogfile "$WORK/ff2pass" -an -f null /dev/null </dev/null
$FF -y -hide_banner -loglevel error -nostdin -i "$INT" -c:v "$CODEC" -preset "$PRESET" \
    ${VF:+$VF} -b:v ${TB}k -pass 2 -passlogfile "$WORK/ff2pass" -an "$OUT1" </dev/null \
    || err "arm 1 encode failed"

# --- arm 2: per-GOP optimizer -------------------------------------------------
echo "== arm 2: optimize.sh ($CODEC, ${MODEL##*/}) -> $OUT2"
(cd "$P" && tools/optimize.sh "$INT" --codec "$CODEC" --target-kbps "$TB" \
    --model "$MODEL" ${SCALEARG[@]+"${SCALEARG[@]}"} \
    --out "$OUT2" --report "${OUT2%.mp4}.report.json") \
    || { echo "arm 2 failed (optimize.sh exit $?) — see report dir" >&2; }

# --- summary ------------------------------------------------------------------
$PY -I - "$OUT1" "$OUT2" "$TB" <<'PY'
import os, sys, subprocess
out1, out2, tgt = sys.argv[1], sys.argv[2], int(sys.argv[3])
FP = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffprobe_g"
def kbps(p):
    d = float(subprocess.check_output([FP, "-v", "quiet", "-show_entries",
        "format=duration", "-of", "csv=p=0", p], text=True).strip())
    return os.path.getsize(p) * 8 / d / 1000
def frames(p):
    return int(subprocess.check_output([FP, "-v", "quiet", "-count_frames",
        "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
        "-of", "csv=p=0", p], text=True).strip())
print(f"{'arm':6} {'kbps':>8} {'vs target':>10} {'frames':>7}  file")
for name, p in (("plain", out1), ("opt", out2)):
    try:
        k = kbps(p)
        print(f"{name:6} {k:8.1f} {100*(k-tgt)/tgt:+9.1f}% {frames(p):7}  {p}")
    except Exception as e:
        print(f"{name:6}  MISSING ({type(e).__name__})  {p}")
PY
echo "optimizer report: ${OUT2%.mp4}.report.json"
