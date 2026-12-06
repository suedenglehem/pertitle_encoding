#!/usr/bin/env bash
# Extend training grid to crf 42..52 (the operating range the demo's beta
# calibration actually reaches). Encodes new crfs into existing work dirs,
# then rebuilds merged jsonls (rebuild_jsonl scans all enc_crf*.mp4).
set -euo pipefail
cd /dd2/andrei/pertitle
PY=.venv/bin/python
NEW=42,44,46,48,50,52
declare -A SRC=([1]=clip.mp4 [2]=clip2.mp4 [3]=clip3.mp4 [4]=clip4.mp4 [5]=clip5.mp4 [6]=clip6.mp4 [7]=clip7.mp4)
for c in 1 2 3 4 5 6 7; do
    echo "=== clip$c new crfs ==="
    $PY -I tools/build_dataset.py "phase1/${SRC[$c]}" --tag "clip$c" --crfs "$NEW"
    $PY -I tools/rebuild_jsonl.py "dataset/_clip$c" --tag "clip$c"
done
echo EXTEND_GRID_OK
