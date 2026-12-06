#!/usr/bin/env bash
# 6-clip corpus (960 rows): train all6 + held-out c13456 (clip2 out), then
# bits-head diagnostic on clip2's aliasing GOPs (11,12,6,7) vs 2-pass truth.
set -euo pipefail
cd /dd2/andrei/pertitle
PY=.venv/bin/python

for c in 1 2 3 4 5 6 7; do
    [ -f dataset/clip$c.jsonl ] || { echo "MISSING dataset/clip$c.jsonl"; exit 1; }
done

echo "=== train all6 (rich) ==="
$PY -I tools/train.py dataset/clip{1,2,3,4,5,6,7}.jsonl --out models/model_all7.joblib
echo "=== train c13456 (clip2 held out) ==="
$PY -I tools/train.py dataset/clip1.jsonl dataset/clip3.jsonl dataset/clip4.jsonl \
    dataset/clip5.jsonl dataset/clip6.jsonl dataset/clip7.jsonl --out models/model_c134567.joblib

echo "=== bits-head diagnostic on clip2 (in-sample all6) ==="
$PY -I - <<'EOF'
import json, subprocess, os, joblib, sys, numpy as np
sys.path.insert(0, "tools")
import fvec
F="/dd2/andrei/ffmpeg-docker/ffmpeg-src"
LD=":".join(f"{F}/{d}" for d in ["libavutil","libavcodec","libavformat","libavfilter","libswscale","libswresample"])
env=dict(os.environ, LD_LIBRARY_PATH=LD)
FP=f"{F}/ffprobe_g"
out=subprocess.check_output([FP,"-v","quiet","-select_streams","v:0","-show_entries","packet=pts,size","-of","csv=p=0","phase1/base_clip2.mp4"],text=True,env=env)
rows=[l.split(",") for l in out.strip().splitlines() if l.strip()]
rows.sort(key=lambda r: float(r[0]))
bits={}
for i,(_,s) in enumerate(rows): bits.setdefault(i//48,[]).append(int(s))
bits={g:sum(v) for g,v in bits.items()}
d=json.load(open("phase1/vmaf_base_clip2.json"))
sc=[f["metrics"]["vmaf"]["score"] if isinstance(f["metrics"]["vmaf"],dict) else f["metrics"]["vmaf"] for f in d["frames"]]
vmaf={g: sum(sc[g*48:(g+1)*48])/len(sc[g*48:(g+1)*48]) for g in range(16)}
feats=json.load(open("phase1/features_clip2.json"))["gops"]
for tag,m in [("all6","models/model_all7.joblib"),("c134567","models/model_c134567.joblib")]:
    M=joblib.load(m)["models"]
    print(f"--- {tag}: gop cpx truth_bits pred_bits@44 | truth_vmaf pred_vmaf@44")
    for g in [6,7,8,11,12]:
        f=[x for x in feats if x["gop"]==g][0]
        x=np.array([fvec.gop_x(44,f)])
        pb=M["bits"].predict(x)[0]; pv=M["vmaf"].predict(x)[0]
        print(f"  {g:3d} {f['complexity']:6.1f} {bits[g]:8d} {np.exp(pb)*48:9.0f} | {vmaf[g]:7.1f} {pv:6.1f}")
EOF
echo PIPELINE1120_OK
