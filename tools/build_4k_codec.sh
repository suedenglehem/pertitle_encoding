#!/usr/bin/env bash
# 4K-regime corpus for the non-x264 codecs (task: 4K corpora for x265 + AV1).
# Same 720p work copies as dataset4k (phase1_4k720, derived from the 4K cuts);
# build_dataset.py runs the full pipeline (features + CRF-grid encodes + VMAF)
# with --codec/--preset matching the optimize.sh actuator path
# (x265 -> medium, AV1 -> preset 8). Step-1 crf grid from day one (HGB
# staircase lesson from model_4k720). Resumable (skips existing jsonl).
#
# Usage: build_4k_codec.sh CODEC PRESET "CRF_LIST" OUTDIR
#   build_4k_codec.sh libx265   medium "14,15,...,40" dataset4k_x265
#   build_4k_codec.sh libsvtav1 8      "16,...,52"    dataset4k_av1
set -uo pipefail
cd /dd2/andrei/pertitle
CODEC=${1:?usage: build_4k_codec.sh CODEC PRESET CRF_LIST OUTDIR}
PRESET=${2:?}
CRFS=${3:?}
OUTDIR=${4:?}
mkdir -p "$OUTDIR"
for f in phase1_4k720/*.mp4; do
    c=$(basename "$f" .mp4)
    [ -f "$OUTDIR/$c.jsonl" ] && { echo "$c done"; continue; }
    echo "$c"
done | xargs -P4 -I{} .venv/bin/python -I tools/build_dataset.py \
    phase1_4k720/{}.mp4 --tag {} --crfs "$CRFS" --gop 48 \
    --preset "$PRESET" --codec "$CODEC" --outdir "$OUTDIR"
echo "BUILD4K_${CODEC}_OK"
