#!/usr/bin/env bash
# 4K-regime A/B: optimizer (--scale 1280x720 from the 4K SOURCE) vs x264 2-pass
# ABR through the IDENTICAL scale chain, targets 1000/2000/3000 kbps -> 720p25.
# VMAF reference: the 720p crf8 work copy (downscaled source). Resumable.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
FF="nice -n 10 $F/ffmpeg_g"
FP="nice -n 10 $F/ffprobe_g"
P=/dd2/andrei/pertitle
T=$P/tools; W=$P/phase1_4k; W2=$P/phase1_4k720; R=/tmp/demo4k
MODEL=$P/models/model_4k720.joblib
PY=$P/.venv/bin/python
VF="fps=25,scale=1280:720:flags=area,format=yuv420p"
cd "$P"
mkdir -p $R
for t in uhd1 uhd5 sy2 sy3; do
  for tg in 1000 2000 3000; do
    o=$R/${t}_${tg}_opt.mp4; b=$R/${t}_${tg}_2p.mp4
    if [ ! -s "$o" ]; then
        tools/optimize.sh "$W/$t.mp4" --codec libx264 --target-kbps "$tg" \
            --model "$MODEL" --scale 1280x720 --out "$o" --report "$R/${t}_${tg}_opt.json" \
            >"$R/${t}_${tg}_opt.log" 2>&1 || echo "opt FAIL $t $tg (see $R/${t}_${tg}_opt.log)"
    fi
    if [ ! -s "$b" ]; then
        $FF -y -hide_banner -loglevel error -nostdin -i "$W/$t.mp4" -c:v libx264 \
            -preset medium -vf "$VF" -b:v ${tg}k -pass 1 -an -f null /dev/null </dev/null
        $FF -y -hide_banner -loglevel error -nostdin -i "$W/$t.mp4" -c:v libx264 \
            -preset medium -vf "$VF" -b:v ${tg}k -pass 2 -an "$b" </dev/null
        rm -f ffmpeg2pass-0.log*
    fi
    for v in opt 2p; do
        j=$R/vmaf_${t}_${tg}_${v}.json
        [ -s "$j" ] || $FF -y -hide_banner -loglevel error -nostdin -i "$W2/$t.mp4" \
            -i "$R/${t}_${tg}_${v}.mp4" \
            -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$j" -f null - </dev/null 2>/dev/null
    done
    echo "done $t $tg"
  done
done
$PY -I - <<'PY'
import json, os, subprocess
R = "/tmp/demo4k"
FP = "/dd2/andrei/ffmpeg-docker/ffmpeg-src/ffprobe_g"
def kbps(p):
    d = float(subprocess.check_output([FP, "-v", "quiet", "-show_entries",
        "format=duration", "-of", "csv=p=0", p], text=True).strip())
    return os.path.getsize(p) * 8 / d / 1000
def vm(p):
    fr = json.load(open(p))["frames"]
    v = sorted(f["metrics"]["vmaf"] for f in fr)
    n = len(v)
    return sum(v) / n, v[int(.05 * n)], v[0]
print("clip  tgt   kbps(opt/2p)        VMAFmean    p05      min   (opt-2p)")
for t in ["uhd1", "uhd5", "sy2", "sy3"]:
    for tg in [1000, 2000, 3000]:
        try:
            om, op5, omn = vm(f"{R}/vmaf_{t}_{tg}_opt.json")
            bm, bp5, bmn = vm(f"{R}/vmaf_{t}_{tg}_2p.json")
            print(f"{t:5} {tg:5}  {kbps(f'{R}/{t}_{tg}_opt.mp4'):6.0f}/{kbps(f'{R}/{t}_{tg}_2p.mp4'):6.0f}"
                  f"   {om-bm:+6.2f}  {op5-bp5:+6.2f}  {omn-bmn:+6.2f}"
                  f"   (opt {om:.2f} vs base {bm:.2f})")
        except Exception as e:
            print(f"{t:5} {tg:5}  MISSING ({type(e).__name__})")
PY
echo DEMO4K_OK
