#!/usr/bin/env bash
# In-regime dataset: 1080p-class clips (tsduck HD + t_drive share) at crf 18-36,
# the band that encodes 1080p broadcast/film content at 2-8 Mbps. 4-way parallel.
set -uo pipefail
cd /dd2/andrei/pertitle
CRFS=18,20,22,24,26,28,30,32,34,36
for c in hd1 hd2 hd3 hd4 sh1 sh2 sh3 sh4 sh5 sh6 sh7 sh8; do
    [ -f dataset/$c.jsonl ] && { echo "$c done"; continue; }
    [ -s phase1/$c.mp4 ] && echo "$c"
done | xargs -P4 -I{} .venv/bin/python -I tools/build_dataset.py \
    phase1/{}.mp4 --tag {} --crfs "$CRFS" --gop 48
echo HD_DS_OK
