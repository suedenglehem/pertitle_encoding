#!/usr/bin/env bash
# 5-clip corpus pipeline: merge jsonls -> HGB CV (old-5 vs rich-9) -> MLP on GPU.
# Run after tools/build_dataset.py finished for clip3/4/5.
set -euo pipefail
cd /dd2/andrei/pertitle
PY=.venv/bin/python

for c in 1 2 3 4 5; do
    [ -f dataset/clip$c.jsonl ] || { echo "MISSING dataset/clip$c.jsonl"; exit 1; }
    echo "clip$c: $(wc -l < dataset/clip$c.jsonl) rows"
done

echo "=== HGB old-5 features ==="
FVEC_OLD=1 $PY -I tools/train.py dataset/clip1.jsonl dataset/clip2.jsonl \
    dataset/clip3.jsonl dataset/clip4.jsonl dataset/clip5.jsonl \
    --out models/model_all5_old.joblib

echo "=== HGB rich-9 features ==="
$PY -I tools/train.py dataset/clip1.jsonl dataset/clip2.jsonl \
    dataset/clip3.jsonl dataset/clip4.jsonl dataset/clip5.jsonl \
    --out models/model_all5_rich.joblib

echo "=== MLP (GPU) ==="
$PY -I tools/train_mlp.py dataset/clip1.jsonl dataset/clip2.jsonl \
    dataset/clip3.jsonl dataset/clip4.jsonl dataset/clip5.jsonl \
    --out models/mlp_all5.joblib

echo PIPELINE800_OK
