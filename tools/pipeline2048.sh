#!/usr/bin/env bash
# 7-clip corpus with extended grid (crf 22..52, ~2048 rows): train all9 +
# held-out c134567 (clip2 out), then bits-head diagnostic on clip2 at the
# OPERATING crf band (42..50) vs dataset truth.
set -euo pipefail
cd /dd2/andrei/pertitle
PY=.venv/bin/python

for c in 1 2 3 4 5 6 7; do
    [ -f dataset/clip$c.jsonl ] || { echo "MISSING dataset/clip$c.jsonl"; exit 1; }
done

echo "=== train all9 (extended grid) ==="
$PY -I tools/train.py dataset/clip{1,2,3,4,5,6,7,8}.jsonl --out models/model_all9.joblib
echo "=== train c134567 (clip2 held out) ==="
$PY -I tools/train.py dataset/clip1.jsonl dataset/clip3.jsonl dataset/clip4.jsonl \
    dataset/clip5.jsonl dataset/clip6.jsonl dataset/clip7.jsonl --out models/model_c134567.joblib

echo "=== bits-head diagnostic on clip2, crf 42..50 band ==="
$PY -I - <<'EOF'
import json, sys, joblib, numpy as np
sys.path.insert(0, "tools")
import fvec
true = {}
for l in open("dataset/clip2.jsonl"):
    r = json.loads(l)
    true[(r["gop"], r["crf"])] = (r["labels"]["bits"], r["labels"]["vmaf_mean"])
feats = json.load(open("phase1/features_clip2.json"))["gops"]
for tag, m in [("all9", "models/model_all9.joblib"),
               ("c134567", "models/model_c134567.joblib")]:
    M = joblib.load(m)["models"]
    print(f"--- {tag}: gop crf truth_bits pred_bits | truth_vmaf pred_vmaf")
    for g in [6, 7, 11, 12]:
        f = [x for x in feats if x["gop"] == g][0]
        for crf in [42, 44, 46, 48, 50]:
            tb, tv = true.get((g, crf), (0, 0))
            x = np.array([fvec.gop_x(crf, f)])
            pb = np.exp(M["bits"].predict(x)[0]) * 48
            pv = M["vmaf"].predict(x)[0]
            print(f"  {g:3d} {crf} {tb:9d} {pb:9.0f} | {tv:7.1f} {pv:6.1f}")
EOF
echo PIPELINE2048_OK
