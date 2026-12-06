#!/usr/bin/env bash
# Re-extract features (now with ydif_c/ydif_ratio coarse-scale pass) for all
# 6 clips and rebuild jsonls from existing encodes — no re-encode, no re-VMAF.
set -euo pipefail
cd /dd2/andrei/pertitle
PY=.venv/bin/python
declare -A SRC=([1]=clip.mp4 [2]=clip2.mp4 [3]=clip3.mp4 [4]=clip4.mp4 [5]=clip5.mp4 [6]=clip6.mp4 [7]=clip7.mp4)
for c in 1 2 3 4 5 6 7; do
    w=dataset/_clip$c
    [ -d "$w" ] || { echo "MISSING $w"; exit 1; }
    $PY -I tools/extract_features.py "phase1/${SRC[$c]}" 48 --out "$w/features.json" \
        --stats-log "$w/stats.log"
    $PY -I tools/rebuild_jsonl.py "$w" --tag "clip$c"
done
echo REFRESH7_OK
