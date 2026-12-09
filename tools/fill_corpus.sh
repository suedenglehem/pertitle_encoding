#!/usr/bin/env bash
# Self-healing corpus fill: repeatedly rebuild ONLY the missing clips until 12/12.
# Rationale (measured 2026-12-08): under multi-clip parallel load the signalstats
# feature step (extract_features.py -> ffmpeg) intermittently exits 1 (alloc under
# memory pressure from co-running encodes/VMAF; its stderr is hidden by
# build_dataset.run()). Sequential-ish passes shed load, so retries converge.
# Usage: fill_corpus.sh CODEC PRESET CRFS OUTDIR [MAX_PASSES] [CLIPDIR] [JOBS]
# JOBS=1 (serial) is the regime where contention-killed encodes/features never recur
set -uo pipefail
cd /dd2/andrei/pertitle
CODEC=${1:?}; PRESET=${2:?}; CRFS=${3:?}; OUTDIR=${4:?}
PASSES=${5:-4}; CLIPDIR=${6:-phase1_4k720}; JOBS=${7:-2}
NCLIP=$(ls "$CLIPDIR"/*.mp4 | wc -l)
for pass in $(seq 1 "$PASSES"); do
    missing=$(for f in "$CLIPDIR"/*.mp4; do c=$(basename "$f" .mp4)
        [ -f "$OUTDIR/$c.jsonl" ] || echo "$c"; done)
    [ -z "$missing" ] && { echo "FILL_COMPLETE $OUTDIR $NCLIP/$NCLIP (pass $pass)"; exit 0; }
    echo "== pass $pass: $(echo "$missing" | wc -l) clips missing: $(echo $missing)"
    # shellcheck disable=SC2086
    echo "$missing" | xargs -P"$JOBS" -I{} .venv/bin/python -I tools/build_dataset.py \
        "$CLIPDIR"/{}.mp4 --tag {} --crfs "$CRFS" --gop 48 \
        --preset "$PRESET" --codec "$CODEC" --outdir "$OUTDIR"
done
n=$(ls "$OUTDIR"/*.jsonl 2>/dev/null | wc -l)
echo "FILL_INCOMPLETE $OUTDIR $n/12 after $PASSES passes"
exit 1
