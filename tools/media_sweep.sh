#!/usr/bin/env bash
# PRD 20 media-correctness sweep: synthetic source matrix through the
# optimizer (strict = media gate active), plus verify of committed artifacts.
set -uo pipefail
F=/dd2/andrei/ffmpeg-docker/ffmpeg-src
export LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample
T=/dd2/andrei/pertitle/tools
W=/dd2/andrei/pertitle/phase1
FF="nice -n 10 $F/ffmpeg_g"
PY=/dd2/andrei/pertitle/.venv/bin/python
M=/tmp/mm; mkdir -p $M
SRC=$W/sh4.mp4
MODEL=$W/../models/model_hd12.joblib

mk(){ $FF -y -hide_banner -loglevel error -i "$1" "${@:3}" -t 6 -an "$M/$2.mp4" && echo "built $2"; }

mk $SRC v25p       -c:v libx264 -preset fast -pix_fmt yuv420p
mk $SRC v2997      -vf "fps=30000/1001" -c:v libx264 -preset fast
mk $SRC v5994      -vf "fps=60000/1001" -c:v libx264 -preset fast
mk $SRC v10bit     -vf "format=yuv420p10le" -c:v libx264 -preset fast
mk $SRC v422       -vf "format=yuv422p" -c:v libx264 -preset fast
mk $SRC vburned    -vf "drawbox=x=10:y=ih-80:w=200:h=60:color=white@0.8:t=fill" -c:v libx264 -preset fast
mk $SRC vfadeflash -vf "fade=t=in:st=0:d=1,fade=t=out:st=5:d=1,drawbox=x=0:y=0:w=iw:h=ih:color=white@0.95:t=fill:enable='between(t,2.9,3.0)'" -c:v libx264 -preset fast
$FF -y -hide_banner -loglevel error -ss 0 -t 6 -i $SRC -vf "fps=50,interlace=scan=tff" -c:v libx264 -preset fast $M/vinterlaced.mp4 && echo built vinterlaced
$FF -y -hide_banner -loglevel error -i $SRC -t 6 -vf "setpts=N/25/TB+0.4*sin(N/9)" -c:v libx264 -preset fast $M/vvfr.mp4 && echo built vvfr

echo "=== A: matrix through optimizer (strict media gate)"
for v in v25p v2997 v5994 v10bit v422 vburned vfadeflash vinterlaced vvfr; do
    tools_opt=$($T/optimize.sh $M/$v.mp4 --codec libx264 --target-kbps 4000 \
        --model $MODEL --strict --out $M/${v}_opt.mp4 --report $M/${v}_opt.json 2>&1 | tail -1)
    echo "$v: exit=$? | $tools_opt"
done

echo "=== B: TS discontinuity (source is MPEG-TS with pts gap)"
$FF -y -loglevel error -i $SRC -t 3 -c:v libx264 -preset fast -bsf:v h264_mp4toannexb $M/a.ts
$FF -y -loglevel error -i $SRC -ss 5 -t 3 -c:v libx264 -preset fast -bsf:v h264_mp4toannexb $M/b.ts
ffmpeg_pts_gap(){ :; }
export LD_LIBRARY_PATH; $FF -y -loglevel error -i $M/a.ts -i $M/b.ts -filter_complex \
  "[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS+8/TB[b];[a][b]concat=n=2:v=1" -c:v libx264 -preset fast $M/gap.ts
$T/optimize.sh $M/gap.ts --codec libx264 --target-kbps 4000 --model $MODEL \
    --out $M/gap_opt.mp4 --report $M/gap_opt.json 2>&1 | tail -1; echo "gap: exit=$?"

echo "=== C: A/V sync via -c:a copy mux (product path leaves audio untouched)"
$FF -y -loglevel error -t 6 -i $SRC -f lavfi -i "sine=frequency=440:duration=6" \
    -c:v libx264 -preset fast -c:a aac -shortest $M/av_src.mp4
$T/optimize.sh $M/av_src.mp4 --codec libx264 --target-kbps 4000 --model $MODEL \
    --out $M/av_v.mp4 --report $M/av_v.json >/dev/null 2>&1
$FF -y -loglevel error -i $M/av_v.mp4 -i $M/av_src.mp4 -map 0:v -map 1:a -c copy -shortest $M/av_out.mp4
python3 -I -c "
import subprocess, json, os
env=dict(os.environ, LD_LIBRARY_PATH='$LD_LIBRARY_PATH')
d=json.loads(subprocess.check_output(['$F/ffprobe_g','-v','quiet','-show_streams',
    '-show_entries',
    'stream=codec_type,start_time,duration','-of','json','$M/av_out.mp4'],text=True,env=env))
st={s['codec_type']:s for s in d['streams'] if s['codec_type'] in ('video','audio')}
vs,as_=st['video'],st['audio']
print('A/V start diff %.3fs dur diff %.3fs' % (abs(float(vs['start_time'])-float(as_['start_time'])),
      abs(float(vs['duration'])-float(as_['duration']))))"

echo "=== D: committed phase1 artifacts (frames/PTS/decode vs source)"
check(){ $PY -I $T/verify_media.py $1 $2 --json $2.mv.json | head -1; }
check $W/sh4.mp4 $W/opt1p_sh4_4000_libsvtav1.mp4
check $W/sh4.mp4 $W/base_sh4_4000_libx264_cbr.mp4
check $W/sh4.mp4 $W/optloop_model_hd12_sh4_w0.0_mean_4000_libx264_cbr.mp4
check $W/sh4.mp4 $W/base_sh4_4000_hevc_nvenc.mp4
check $W/sh4.mp4 $W/opt1p_cbr_sh4.mp4 2>/dev/null || true

echo "=== E: negative controls (verifier must FAIL on broken media)"
head -c $(( $(stat -c%s $M/v25p_opt.mp4) * 60 / 100 )) $M/v25p_opt.mp4 > $M/trunc.mp4
$PY -I $T/verify_media.py $M/v25p.mp4 $M/trunc.mp4 --json $M/trunc.mv.json; echo "trunc: exit=$?"
$FF -y -loglevel error -i $M/v25p.mp4 -vf scale=iw/2:ih/2 -c:v libx264 -preset fast $M/small.mp4
$PY -I $T/verify_media.py $M/v25p.mp4 $M/small.mp4 --json $M/small.mv.json; echo "scale: exit=$?"
echo SWEEP_DONE
