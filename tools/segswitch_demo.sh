#!/usr/bin/env bash
# Backlog #2b prototype: segment-level PRESET switching (mid-stream profile/rd
# switching is API-blocked; scene-keyed multi-encode+concat is the feasible form).
# Our qp_probe offsets already switch RATE per GOP; this switches the R-D CURVE:
# complex segments (high ydif) get the strong preset, easy ones a fast preset,
# at the SAME per-segment rate target. Win metric: VMAF parity at lower encode
# time, or higher VMAF at parity time. Clips: sh3 (scene cuts) + sh4 (control).
set -u
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
T=/dd2/andrei/pertitle/tools; W=/dd2/andrei/pertitle/phase1
FF="nice -n 10 $F/ffmpeg_g"; PY=/dd2/andrei/pertitle/.venv/bin/python
CLIP=${1:-$W/sh3.mp4}; TARGET=4000; GOP=48; FPS=25
S=/tmp/seg_$(basename "$CLIP" .mp4); rm -rf $S; mkdir -p $S
NFR=$($F/ffprobe_g -v quiet -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$CLIP")

$PY -I $T/scene.py "$CLIP" --out $S/bnd.json --fps $FPS --frames $NFR --mode on >/dev/null 2>&1
$PY -I $T/extract_features.py "$CLIP" $GOP --bounds $S/bnd.json --out $S/f.json --stats-log $S/stats.log >/dev/null 2>&1
$PY -I - <<PY
import json, bisect
b = json.load(open("$S/bnd.json"))["bounds"]
gops = json.load(open("$S/f.json"))["gops"]
segs = {}
for g in gops:
    s = b[max(0, bisect.bisect_right(b, g["gop"] * $GOP) - 1)]
    segs.setdefault(s, []).append(g)
comp = {s: sum(x["ydif"] * x["len"] for x in gs) / sum(x["len"] for x in gs)
        for s, gs in segs.items()}
vals = sorted(comp.values())
lo, hi = vals[int(.33 * (len(vals) - 1))], vals[int(.66 * (len(vals) - 1))]
nfr = sum(g["len"] for g in gops)
rows = []
for i, s in enumerate(b):
    e = b[i + 1] if i + 1 < len(b) else nfr
    c = comp.get(s)
    p = "fast" if c is None else ("medium" if c > hi else ("veryfast" if c < lo else "fast"))
    rows.append((round(s / $FPS, 4), round((e - s) / $FPS, 4), p, round(c or 0, 2)))
open("$S/segs.tsv", "w").write("\n".join(f"{a}\t{b_}\t{c}\t{d}" for a, b_, c, d in rows) + "\n")
print("segments(start,preset):", [(a, p) for a, _, p, _ in rows][:8], "lo/hi ydif", round(lo, 2), round(hi, 2))
PY

cat > $S/enc.sh <<'EOS'
#!/usr/bin/env bash
# NOTE: ffmpeg reads stdin by default and would eat the redirected segs.tsv
# inside the while-read loop — -nostdin (and </dev/null) is mandatory here.
FF="$1"; CLIP="$2"; S="$3"; TARGET="$4"
i=0; : > "$S/list.txt"
while IFS=$'\t' read -r stf lensec pr cx; do
    $FF -y -hide_banner -loglevel error -nostdin -i "$CLIP" -ss "$stf" -t "$lensec" \
        -c:v libx264 -preset "$pr" -b:v "${TARGET}k" -an "$S/seg_$i.mp4" </dev/null
    echo "file '$S/seg_$i.mp4'" >> "$S/list.txt"
    i=$((i + 1))
done < "$S/segs.tsv"
if [ "$(wc -l < "$S/list.txt")" -ne "$(wc -l < "$S/segs.tsv")" ]; then
    echo "ERROR: encoded $(wc -l < "$S/list.txt") of $(wc -l < "$S/segs.tsv") segments" >&2
    exit 1
fi
$FF -y -hide_banner -loglevel error -nostdin -f concat -safe 0 -i "$S/list.txt" -c copy "$S/sw.mp4" </dev/null
EOS

echo "== uniform medium"
/usr/bin/time -f "%es" bash -c "$FF -y -hide_banner -loglevel error -nostdin -i '$CLIP' \
    -c:v libx264 -preset medium -b:v ${TARGET}k -an $S/uni.mp4" 2>$S/uni.time
echo "== switched (per-segment preset, same rate target)"
/usr/bin/time -f "%es" bash $S/enc.sh "$FF" "$CLIP" "$S" "$TARGET" 2>$S/sw.time
[ -f $S/sw.mp4 ] || { echo "sw encode FAILED — enc.sh log:"; cat $S/sw.time; exit 1; }

for v in uni sw; do
    $FF -y -hide_banner -loglevel warning -nostdin -i "$CLIP" -i $S/$v.mp4 \
        -lavfi "[0:v][1:v]libvmaf=log_fmt=json:log_path=$S/vmaf_$v.json" -f null - 2>/dev/null
done
$PY -I - <<PY
import json, os, statistics
def kbps(p): return os.path.getsize(p) * 8 / 30 / 1000
def m(v):
    fr = json.load(open("$S/vmaf_" + v + ".json"))["frames"]
    v_ = sorted(f["metrics"]["vmaf"] for f in fr)
    n = len(v_)
    return statistics.mean(v_), v_[int(.05 * n)], v_[0]
mu, p5, mn = m("uni"); su, sp, sm = m("sw")
print("uni: %6.0f kbps VMAF mean %.3f p05 %.2f min %.2f  enc %ss" % (
    kbps("$S/uni.mp4"), mu, p5, mn, open("$S/uni.time").read().strip()))
print("sw : %6.0f kbps VMAF mean %.3f p05 %.2f min %.2f  enc %ss" % (
    kbps("$S/sw.mp4"), su, sp, sm, open("$S/sw.time").read().strip()))
PY
