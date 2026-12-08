#!/usr/bin/env bash
# 4K-extension dataset: 720p work copies (from phase1_4k720) at the CRF band that
# covers 1-3 Mbps outputs. Reuses build_dataset.py (features + encodes + VMAF ->
# per-GOP rows). Parallel; resumable (skips existing jsonl).
# Usage: build_4k.sh "26,28,...,46"   (CRF band from the stage-3 probe)
set -uo pipefail
cd /dd2/andrei/pertitle
CRFS=${1:?usage: build_4k.sh CRF_LIST}
mkdir -p dataset4k
for f in phase1_4k720/*.mp4; do
    c=$(basename "$f" .mp4)
    [ -f dataset4k/$c.jsonl ] && { echo "$c done"; continue; }
    echo "$c"
done | xargs -P4 -I{} .venv/bin/python -I tools/build_dataset.py \
    phase1_4k720/{}.mp4 --tag {} --crfs "$CRFS" --gop 48 --outdir dataset4k
echo BUILD4K_OK
