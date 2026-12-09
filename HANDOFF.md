# HANDOFF — pertitle (GOP-VMAF)

## Current goal (user, 2026-12-05)
1. **First win:** demonstrate our algorithm beats fixed-parameter encoding on total VMAF at matched bitrate.
   Baseline bar raised by user: **must beat x264 2-pass ABR** (fixed param set) with a **1-pass** algorithm.
2. Codec order: **H.264 CPU first → x265 → h264 NVENC(GPU) → AV1**.
3. Training hardware (user): **2× RTX 3090** (present: 2×3090 + 3080 Ti, CUDA 13.0).

## Environment
- FFmpeg 9.1 tree: `/dd2/andrei/ffmpeg-docker/ffmpeg-src` (git master 6946f3b0f9; configured natively — see `ffbuild/config.log` line 1 for exact configure cmd; `--enable-libvmaf` libvmaf 3.2.0, NVENC, CUDA nvcc sm_86).
- Run tree binaries: use `ffmpeg_g`/`ffprobe_g` with
  `LD_LIBRARY_PATH=$F/libavutil:$F/libavcodec:$F/libavformat:$F/libavfilter:$F/libswscale:$F/libswresample`
  (plain `./ffmpeg` picks up stale /usr/local/lib libs → "Unknown filter").
- Build: `make -j32` in tree. Docker pipeline docs: `/dd2/andrei/ffmpeg-docker/HANDOFF.md`.

## Phase 0 — feasibility gate: **PASSED** (2026-12-05)
- Actuator: new filter `vf_qp_probe.c` (registered in `allfilters.c`+Makefile, configure auto-lists it):
  attaches full-frame `AV_FRAME_DATA_REGIONS_OF_INTEREST` per GOP → libx264 maps to per-MB
  quant_offsets (`setup_roi`, needs AQ on = default). Single-pass, live, no encoder restart.
- Gate evidence (640x360 test, gop=25, +10 QP on odd GOPs): hot GOPs used **45% fewer bits**
  (21.6kb vs 49.8kb) — applied control observable in packet sizes.
- Decoder side: h264 decoder exports per-MB QP (`AVVideoEncParams`, `AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS`)
  → applied controls verifiable from the bitstream (for training loop).
- Gotchas fixed: `priv_size` required (NULL priv segfault); `{AV_PIX_FMT_NONE}` pixfmts array = empty list
  (negotiation failure) → omit for all-formats; 9.1 `AVRegionOfInterest` has no `dependency` field;
  commas in `offsets=` need `\,` escaping in filtergraph; `av_clip_double` doesn't exist.

## Phase 1 v0 — iso-bitrate demo H.264 CPU (clip: 6-scene synthetic 720p25, 750f, libvmaf 3.2):
Target 800 kbps, preset medium; optimizer = CRF28 + per-GOP offsets from signalstats features
(`YDIF`,`YMAX-YMIN`,`SATAVG` → complexity proxy; offsets = α·log2(c_med/c_i) clipped ±8, +global β;
β calibrated 6.11, matched 821 kbps; x264 CRF sensitivity here ≈ 3.2 QP/octave, NOT 6).

| mode            |  kbps | VMAF mean | p05  | p01  | min  |
|-----------------|-------|-----------|------|------|------|
| baseline 2-pass | 818.2 | 68.93     | 56.98| 52.14| 46.09|
| optimizer α=4   | 821.3 | 68.61     | 58.92| 56.49| 53.42|
| optimizer α=2   | 821.1 | 68.61     | 58.52| 52.93| —    |
| optimizer α=6   | 823.1 | 68.47     | 58.99| 52.86| —    |

**v0 verdict:** tail quality massively improved (min +7.3, p01 +4.4, p05 +1.9, 10/16 GOP wins) at +0.4% bitrate,
mean −0.32 ≈ parity. x264 2-pass RC already does complexity-weighted redistribution, so pure complexity
reallocation plateaus the mean. **Mean win needs the learned VMAF-aware R-D model (Phase 2).**
Alpha sweep files: phase1/opt_a{2.0,6.0}.mp4, vmaf_a*.json.

**Inverted-U probe (2026-12-06, `plan_offsets.py --mode u`: spend bits on median-complexity GOPs, save on extremes; β calibrated ~800k):**

| mode      | kbps  | mean  | p05  | p01  | min  |
|-----------|-------|-------|------|------|------|
| U γ=4     | 800.9 | 67.40 | 60.31| 59.07| 56.78|
| U γ=6     | 800.5 | 66.90 | 59.46| 58.55| 58.22|
| U γ=8     | 798.4 | 66.34 | 58.24| 57.18| 55.70|

Tail improves further (min +9.6..+12.1, p01 +5..+7 vs baseline) but mean drops MORE (−1.5/−2.0/−2.6).
Conclusion: both heuristics (log-complexity, inverted-U) trade mean↓ for tail↑ vs 2-pass x264.
**Mean VMAF win needs the learned per-GOP R-D/VMAF model (Phase 2) — heuristic plateau confirmed three times.**

## Files changed
- ffmpeg-src: `libavfilter/vf_qp_probe.c` (new; modes: `offsets="a,b,..."` per-GOP QP deltas, `hot_qp` demo mode),
  `libavfilter/allfilters.c`, `libavfilter/Makefile` (registration).
- pertitle: `tools/extract_features.py`, `tools/plan_offsets.py`, `tools/run_phase1_demo.sh`,
  `tools/summarize.py`; artifacts in `phase1/` (clip.mp4 crf10 reference, base.mp4, opt*.mp4, vmaf*.json, features.json).

## Phase 2 — in progress (2026-12-06)
Toolchain: venv `/dd2/andrei/pertitle/.venv` — torch 2.6.0+cu124 (CUDA ok, 3 GPUs), sklearn 1.9.1, numpy.
New tools:
- `tools/build_dataset.py` — per-clip CRF grid (22..40) encode + libvmaf → per-GOP rows
  {clip,gop,crf,features(ydif/range/satavg/complexity),labels(bits,vmaf_mean/p05/min)} → `dataset/NAME.jsonl`.
- `tools/train.py` — multi-head model (log bits/frame, vmaf_mean, vmaf_p05) via sklearn HGB;
  CV split by GOP group (whole curve per fold); saves `models/model.joblib` + eval JSON.
- `tools/allocate.py` — Lagrangian per-GOP allocation over predicted R-D/VMAF curves
  (argmax vmaf−λ·bits on CRF grid, λ bisected to hit target kbps) → qp_probe offsets.
- `tools/run_phase2_demo.sh` — driver: 2-pass baseline vs learned 1-pass, β bitrate calibration, VMAF report.
Status: dataset build running for clip1 (phase1/clip.mp4); clip2.mp4 (scene-distinct) generating;
then train on clip1 → evaluate allocation on clip2 (programme-level split).

## Phase 2 first result (2026-12-06): **MEAN-VMAF WIN vs 2-pass**
Model trained on clip1.jsonl (160 rows, GOP-grouped CV: bits MAE 0.092 log-bits, VMAF 1.21);
allocated on **held-out clip2** (scene-distinct), 1-pass qp_probe vs clip2's own 2-pass 800k baseline:

| metric    | baseline 2-pass | learned 1-pass | delta  |
|-----------|-----------------|----------------|--------|
| kbps      | 630.1           | 608.1          | −3.5%  |
| VMAF mean | 62.65           | 73.25          | **+10.60** |
| VMAF p05  | 22.26           | 22.53          | +0.27  |
| VMAF p01  | 18.43           | 16.39          | −2.04  |
| VMAF min  | 13.16           | 9.25           | −3.91  |

13/16 GOP wins. Heuristic plateau broken — learned R-D/VMAF model delivers the mean win the
heuristics couldn't.

**Strict iso-rate rerun (630 kbps target, damped calibration gain 0.5 + best-iteration kept,
converged iter 5 at 627.3 kbps = −0.45% vs baseline 630.1): mean VMAF 62.65 → 71.79 = +9.14,
11/16 GOP wins.** Tail regressed (p01 −5.92, min −5.39): mean-objective starves noise-scene GOPs.
**Tail sweep (w=0.5/1.0, clip2, 630k): no effect** — p05 head ≈ mean−offset, so `vmaf+w·p05`
preserves curve shape, allocation identical. Fix: **log-VMAF objective** (Σ log vmaf — relative
marginal gain sends bits to starved GOPs).
**Reverse split (train clip2-only → test clip1, 818k): LOSS −6.19 mean, 4/16 wins, +5.8% kbps** —
clip2-only model fits poorly (CV VMAF MAE 5.53 vs clip1's 1.21; noise scenes) and calibration
didn't converge in 8 iters. Lesson: model quality drives the win; more data per programme needed.
**model_c12 (train on clip1+clip2, 320 rows, CV bits 0.265 / vmaf 3.82) objective comparison:**

| run                         | kbps vs base | mean  | p05  | p01  | min  | wins |
|-----------------------------|--------------|-------|------|------|------|------|
| clip1@818 mean-obj          | −2.2%        | −0.27 | −2.89| −0.82| +5.13| 7/16 |
| clip1@818 log-obj           | −2.5%        | −0.25 | −1.22| −0.27| +5.10| 8/16 |
| clip2@630 log-obj (c12)     | −1.7%        | +8.72 | −0.21| −5.92| −5.39| 11/16|

**Summary of the mean-VMAF win (user's gate):**
- Cross-programme (train clip1 → test clip2, iso-rate 627 vs 630 kbps): **mean +9.14** (62.65→71.79).
- clip2 with c12 log-obj: +8.72. clip1 with c12: parity −0.25 at −2.2% bitrate, **min +5.1**.
- Interpretation: 2-pass RC is already near-optimal on smooth content (clip1) → parity + tail bonus;
  on wide-dynamic-range content with noise scenes (clip2) the learned allocator wins big.
- Tail (p01/min) on clip2: log-obj did NOT protect noise GOPs — model underestimates their VMAF
  ceiling (predicts saturation ~30; 2-pass achieves 46-77). Needs more noise-scene data +
  temporal features; p05 head is non-discriminative (≈ mean−offset).

## Phase 2 scaling (2026-12-06, in progress)
**Noise-ceiling diagnostic:** model predicts ~100 VMAF on noise GOPs that measure ~24 → allocator
starves them (tail loss). Root cause: noise GOPs have satavg=0, contrast 4-10, yavg ~35, high ydif
— recognizable, but the complexity proxy rates them SIMPLEST (74 vs 370) and with 320 rows trees
let CRF dominate → ceiling missed. Rich features (ydif_std/p95, contrast, yavg) added
(`tools/fvec.py` shared vector, 9 cols; `extract_features.py` extended) made CV *worse* at 320 rows
(0.265→0.494 bits) — small-data dilution; the real fix is corpus size.
**New clips generated:** clip3 (6 noise strengths alls=8..48 — ceiling data), clip4 (motion:
zoompan/rotate/scroll/mandelbrot/life), clip5 (broadcast mix incl. grain). Datasets building.
**New tools:** `tools/fvec.py` (shared feature vector), `tools/rebuild_jsonl.py` (refresh features
in jsonl without re-encoding), `tools/mlp.py`+`tools/train_mlp.py` (PyTorch MLP on GPU,
pickle-stable heads, bundle compatible with allocate.py — validated end-to-end).
MLP at 320 rows: val vmaf MAE 6.15 (behind HGB 4.14 — small data; expect flip at 800 rows).
Gotchas: `-I` drops script dir from sys.path (insert explicitly); pickle classes must live in an
importable module (mlp.py), not __main__; json.dump needs float() casts of np.float32.

## Phase 2 diagnostics (2026-12-06, 5-clip corpus 800 rows)
**Corpus:** clip1..5 jsonl (160 rows each, rich-9 features; clip4 rebuilt via rebuild_jsonl after
build_dataset fix). Coverage: cpx 74-1170, yavg 3-504, sat 0-453.
**800-row CV:** old-5 bits 0.382 / vmaf 3.88; rich-9 0.404 / 4.17; MLP(GPU) 0.657 / 4.07.
CV rose 640→800 (rich vmaf 3.75→4.17) because clip5 is hard (cpx 233-1170) — corpus difficulty, not regression.
**DEGENERACY BUG FOUND (the tail-loss root cause):** per-GOP diagnostic (model vs 2-pass truth on clip2)
shows bits head overpredicts min-crf bits 10-35× on low-cpx dark noise GOPs (cpx 74-77, yavg 16-35, sat 0:
model predicts 95-97 VMAF where truth is 24). Lagrangian bisection: predicted min bits (all-crf44)
17.6Mb ≫ target 2.36Mb → target unreachable → allocator picks max-crf for ALL GOPs → offsets uniform +12
→ β calibration alone hits bitrate → **identical demo for every model** (bit-exact c12/c134/all5_rich:
mean +8.72, p01 −5.92, min −5.39, 11/16). Model "quality" was never exercised; tail loss = uniform QP lift.
**Fix in progress:** clip6 (`tools/gen_clip6.sh`: 6 dark low-cpx scenes, static life vs fine-grained
cellauto/noise contrast pair, cpx ~40-150 band) → 960-row corpus → retrain → verify bits predictions
in band → re-run demos. `allocate.py` now warns when predicted min bits exceed target (degeneracy guard).
Gotchas: cellauto/life have `ratio` not `fill`, no `d` (use `-t`); noise flags option is `allf`
(`allf=t` = temporal; default = static grain; `flags=a/t` don't exist); cellauto scroll=false dies to
black, scroll=true is near-static band; demo script `cd`s into phase1/ → pass ABSOLUTE SRC and MODEL
paths; old-5 models need `FVEC_OLD=1` for allocate.py; `alls` max 100.
**Refined diagnosis (2nd iteration):** added coarse-scale feature `ydif_ratio` (1/8-scale YDIF / full YDIF
via `scale=iw/8:ih/8:flags=area,signalstats`; extract_features.py + fvec 10th col + rebuild_jsonl keys)
— separates blocky noise (ratio 0.6-1.0, DCT-cheap) from fine noise (0.15-0.3, expensive). CV vmaf
improved 4.61→3.69 (all6). STILL DEGENERATE with real features: clip2 GOP11/12 (cpx 74-77, ratio 0.27,
yavg 33-36, TRUE bits 47k/134k) predicted 803k/675k — tree leaf at cpx~80 averages clip6's BRIGHT
(yavg 63-72) blocky-noise rows (240-900k at crf40). Missing cell = DARK STATIC FINE TEXTURE (bits scale
with luma amplitude). NOTE: an earlier "fixed" direct-allocate test was invalid — it used stale
phase1/features_clip2.json (ratio fed as 0.0); demo re-extracts features in step 2 — always validate
allocations on demo-fresh features.
**clip7** (`tools/gen_clip7.sh`: 6 dark static texture scenes, fine+blocky, yavg 15-40) fills that cell
→ 1120-row corpus. 1120r CV: all7 bits 0.523/vmaf 3.77; c134567 bits 0.544/vmaf 3.57. GOP11/12 STILL
overpredicted (780k/675k vs truth 47k/134k at crf44) — clip7 landed at cpx ~200, not the target cell.

## ROOT CAUSE FOUND (2026-12-06, the real one): grid range, not feature coverage
In-sample probe of model_all7 on clip2 GOP11: predictions at crf22/28/34/40 = 7436/5213/3121/780k vs
truth 7454/5327/3036/778k — **bits head is ACCURATE where it has training data**. Full crf40 sum:
pred 4219kb vs true 4054kb (+4%). The 780k "overprediction at crf44" is flat tree EXTRAPOLATION:
**training grid is crf 22..40 only; the model never saw crf>40.** The demo's β calibration pushes
offsets past +12 (x264 accepts quant_offsets beyond ±12 — the ±12 clip myth is false; json clips ±51)
→ operating point crf ~42-50 → model is flat there → argmax picks max-crf → uniform allocation →
degeneracy for EVERY model. True crf40 total (4054kb) > target (2379kb) → target infeasible below crf40.
**Fix:** `tools/extend_grid.sh` encodes crf 42,44,46,48,50,52 for clips 1-7 (42 encodes+VMAF, running)
→ ~1792-row corpus → retrain model_all8. `allocate.py` GRID widened 18..52. `run_phase2_demo.sh`
BASE_CRF now env-overridable (use BASE_CRF=42 so target sits mid-range and allocation is feasible).
Demo OPT filename includes model tag → per-model outputs kept.
**FIX VERIFIED (pipeline1792.sh, 1792 rows):** CV all8 bits 0.510/vmaf 4.78 (vmaf CV up because the
grid now includes deep-collapse rows where vmaf 20-60 — corpus harder, not regression); c134567 bits
0.507/vmaf 4.86. Operating-band diagnostic on clip2 GOP11: all8 pred bits 391/162/95/60/49k vs truth
361/169/96/65/47k at crf 42/44/46/48/50 (vmaf 28.2/22.6/20.3/20.7/21.1 vs 28.0/22.4/20.4/20.2/20.0) —
**the crf40→50 collapse is now learned; extrapolation gap closed.** Allocation at base 42 target
619.5kbps is NON-DEGENERATE: crfs 30-52 differentiated (starved GOP11/12 at 42/52, cheap GOPs pulled
to 30), no degeneracy-guard warning. clip2 ladder: crf40 4054kb/74.6, crf42 2006kb/70.1, crf44
1118kb/64.1, crf48 545kb/62.5, crf52 417kb/60.9 — target 2379kb sits between crf40 and crf42.
Held-out c134567 bits 1.4-2× over on GOP7/11 (feature-transfer limit), vmaf head weak on GOP6 (84 vs
21-45 truth). **DEMO RESULTS (BASE_CRF=42, target 619.5 vs cached 630.1 2-pass baseline, clip2):**
all8/mean 612.6kbps +19.43 mean, p01 −2.40, min +1.76, 15/16; all8/log+p05w1 619.8 +17.86, p01 −3.06,
min +1.35, 14/16; c134567/mean 617.3 +8.55, p01 −1.33, min −6.73, 11/16; c134567/log+p05w1 615.2
+9.70, p01 −2.34, min +1.50, 13/16. **GATE PASSES by wide margin (1-pass > 2-pass fixed at iso-rate);
tail losses shrank vs old degenerate-uniform (+8.72/p01 −5.92/min −5.39/11-16).** Held-out log objective
fixed GOP6 collapse (43.8→77.1, min flips +1.50). Remaining tail loss = GOP11 (23.6→17.4 in-sample):
flat vmaf curve 28@42→20@50 + demo β calibration is a GLOBAL post-hoc shift (slides flat-curve GOPs
off their cliff without re-optimizing). Adaptive-β (re-anchor alloc to base+β each iter, in
run_phase2_demo.sh): all8/mean 611.6kbps +19.47 p01 −2.51 min +1.02 15/16; c134567/log 626.7 +10.73
p01 −3.69 min −9.88 14/16 (GOP7 starved 30.3 vs 77.2 — held-out bits head 3.3× overpredicts GOP7).
**PER-GOP CLOSED LOOP (`tools/run_phase2_loop.sh`, BEST RESULT): allocate → encode → measure real
per-GOP bits → offset_i += 6·log2(real_i/pred_i) per iter, best-rate encode kept. c134567/log+p05
(HELD-OUT model): 532.6kbps (−15.5% vs baseline rate!), mean +19.41, p05 −0.69, p01 +1.54, min +2.08,
14/16 — ALL tail metrics positive, GOP7 starvation fixed (92.4 vs 77.2), GOP8/9 = 100.0. Steering real
bits to allocated targets makes actuator match model plan (rate-control feedback gap closed).**
Undamped gain oscillates (355→2825→532→7088 kbps; best-iter keeping saves it) → damped variant
(gain 3/doubling, step cap ±4, 10 iters). DAMPED RESULTS: all8/mean 612.7kbps +19.69 p01 −3.42 min
+0.44 (best in-sample mean, converges clean 549-558); c134567/log 518.5kbps +14.48 p01 −2.99 min −0.04
(late oscillation 483→921 persists). **GAIN/CAP NOW ENV-DRIVER (GAIN=2.0 CAP=3.0 converges clean,
no oscillation). MLP VERDICT (models/model_mlp_all8 + mlp_c134567, 400 epochs): MLP LOSES at 1792 rows
— in-sample loop +6.18 mean (vs HGB +19.69), held-out loop COLLAPSES −5.64 mean min 0.0 3/16 (smooth
surface averages cliffs; extrapolates badly on held-out). HGB stays production; MLP needs ~10× data.
clip8 (gen_clip8.sh: 6 grayscale high-cpx noise scenes, GOP7 cell) → 2048-row corpus → model_all9
(bits CV 0.470, GOP11/12 pred within few %); held-out model w/ clip8 = model_c1345678 (bits CV 0.4856
vs 0.5071). gpulock cycle ran end-to-end (acquire→train→release); release bug fixed (nonce= prefix);
loop.sh float32 crash fixed (MLP preds). Closed-loop demos with c1345678 (log+mean, gain2 cap3)
running — GOP7 starvation is the metric to watch.** Undamped c134567 loop at 532.6kbps
(−15.5% rate) mean +19.41 p05 −0.69 p01 +1.54 min +2.08 14/16 — held-out model, ALL tail metrics
positive.** FULL TABLE (vs 630.1kbps 2-pass, baseline mean 62.65): fixed-β all8/mean 612.6 +19.43
p01 −2.40 min +1.76 15/16; adaptive-β all8 611.6 +19.47; loop all8 damped 612.7 +19.69; loop
c134567 undamped 532.6 +19.41 (tail positive); loop c134567 damped 518.5 +14.48; fixed-β c134567/log
615.2 +9.70 min +1.50 13/16. NEXT: (1) per-GOP loop with damping tuned for held-out (oscillation from
bits-head overprediction — try gain 2 cap ±3, more iters); (2) corpus: high-cpx grayscale noise clip
(GOP7 cell) to cut held-out overprediction; (3) x265 adapter (codec order: h264 CPU DONE → h265 →
h264 GPU parked, driver blocks qpDeltaMap → AV1); (4) real footage corpus; (5) MLP on 3090s via
gpulock skill (semaphore created 2026-12-06, ~/.claude/skills/gpulock). Session ended 2026-12-06 for
machine reboot; all pertitle jobs stopped, tree left as-is (no git ops per /savework).

## Next steps (updated 2026-12-06 end-of-session)
1. **Corpus growth (real footage DONE 2026-12-06, 8 clips/1664 rows from fass input):** add UGC
   (high-cpx) + more programmes; train synthetic+real mixed corpus (cpx 0-400 coverage);
   programme-level train/test splits.
2. MLP at scale: **DONE — MLP loses to HGB at 2048-2304 rows (held-out bits mae 1.12 vs 0.54).**
   Needs ~10× data (real corpus adds it) + ONNX export, uncertainty head.
3. NVENC actuator: driver-blocked (qpDeltaMap ignored, 615.78.08) — revisit on other driver/GPU.
   x265 actuator: system libx265 lacks qpfile; SVT-AV1 1.x lacks qpf — source-build to enable
   (x265 qpfile / SVT-AV1 ≥2.0). x264 quant_offsets path remains the control path.
4. Real-content operating points: targets must sit inside the clip's crf ladder (real5 ladder
   tops at 99kbps — pick low targets); allocator grid floor now 22 (= training floor).
5. Realtime: qp_probe actuator is already live-compatible (per-frame side data, no restart, <1ms).

## Experiments in flight (2026-12-06, user away ~3h)
- **clip9** structured high-cpx grayscale (cellauto/life/gradients+noise/mandelbrot) — built to teach
  the steep-vmaf regime clip2-GOP7 lives in (clip8's pure-noise scenes have flat curves → c1345678
  under-predicts GOP7 vmaf at crf34-40). Dataset 16 crfs 22..52. Then: retrain `model_c13456789`
  (held-out) + `model_all10`; re-run 1200k closed-loop; metric = GOP7 vmaf-head transfer.
- **Real footage** (user granted `/dd2/andrei/fass/media/input`, 78 files h264/mpeg2/hevc): 8 files
  normalized to 720p25 30s → `phase1/real1..8.mp4` (real7/real8 identical — 43/46_input1.ts duplicates).
  Dataset build in flight. Next: train on real corpus, demo on held-out real clip.
- **nvenc worth-it test** (user ask): h264_nvenc CBR/2-pass vs x264 2-pass at 619.5k on clip2
  (VMAF + file size). Note: nvenc ACTUATOR is driver-blocked (qpDeltaMap ignored, see above) —
  test measures plain nvenc quality/speed, not our control path.
- **2-pass strict CBR fixed-rate test** (user ask): x264 2-pass with -minrate/-maxrate/-bufsize at
  619.5k; compare file size vs our 1-pass optimized file (our opt overshoots/undershoots target;
  CBR pins size = bitrate×duration).
- MLP-at-scale on 3090s (user: "2 rtx3090 free, you can use them") — gpulock acquired nonce
  ad6bc2513f0fba7b, released at end. Result: MLP loses to HGB at 2048-2304 rows.
  Held-out c13456789 (clip2 out): MLP bits val mae **1.12** / vmaf **8.25** vs HGB CV **0.54/4.91**.
  In-sample all9 val: 0.71/6.26 — MLP fits training clips better than it generalizes.
  **HGB stays production; MLP crossover needs ~10× data (real footage corpus adds it).**
- Real corpus trained: `model_real8` (1664 rows) bits CV mae **0.164**, vmaf **0.90**;
  held-out `model_real_ho5` (real5 out): bits **0.16**, vmaf **1.02** — real broadcast content is
  far more predictable than synthetic (vmaf mae 1.0 vs ~4.9 on synthetic corpus). 800k closed-loop
  demo on held-out real5. At 800k the baseline 2-pass ABR SATURATES real5 (vmaf 97.4/GOP — easy
  1080p→720p broadcast content): optimizer 0/14 GOPs, min −6.5 — no headroom, allocation noise only.
  Re-run at 300k (baseline in 60-85 regime) in flight. Lesson: on easy content choose target where
  baseline has headroom.
- **Real-footage held-out demo (real5 = 32_input2.mp4 hevc-720p50; real6 = 40_main.mp4;
  out-of-corp model real_ho5) @ 20 kbps:**
  opt 25.2 vs base 28.4 kbps (−11% bits): mean **76.46→89.02 (+12.56)**, p05 +4.51, p01 **+22.27**,
  min **+28.69**, 11/14 GOPs. Starved GOPs rescued (47→67, 62.7→86.8, 64.8→90.2). real5's crf ladder
  tops at 99 kbps (crf22) — targets above that are out of the model's domain; 20k = headroom regime.
  Allocator grid floor fixed to 22 = training floor (model flat-extrapolates below crf22 — same
  root cause as the original clip2 degeneracy).
- Real-footage coverage finding: broadcast clips are LOW-complexity (cpx 0-69, vmaf 44-99) —
  below the synthetic training domain (cpx 55-400). The real corpus supplies the low-cpx regime;
  closed-loop calibration (measured bits) absorbs the out-of-domain allocation start.
- **tsduck corpus expansion (user ask "more clips", in flight 2026-12-07):** 90 .ts / 23 GB / 25
  categories probed (`tools/tsduck_probe.sh`); 11 decode-OK categories → `tools/gen_real2.sh` →
  `real9..real19.mp4` (astra-sgt, australia-dttv, brazil×2, france-dttv 4K, france-dvbt2-uhd 4K,
  italy, poland, russia, uk-freeview, usa-atsc). FAIL: multi-program muxes + T2MI files.
  First signal: real9 (usa-atsc 551? — astra) cpx 100-107 = HIGH-complexity real content, fills the
  gap left by the low-cpx fass broadcast set. Dataset build (16 crfs × 11 clips ≈ 2800 rows) in
  flight → then `model_all28` (9 synthetic + 19 real) + `model_ho10` (real10 out) via /tmp/mixed_chain.sh.
  Build parallelized (batches of 5, /tmp/real2_par.sh). real9 ladder: 129kbps@crf22 → 4kbps@crf52,
  vmaf 96.4→46.2 — high temporal cpx, spatially simple; demo target 18k (crf36, vmaf 86 headroom).
- **Mux-salvage queued (task #6):** probe-FAILed multi-program muxes (japan, netherlands, spain,
  hotbird, uk-italy-bskyb, france-astra) carry 3–6 programmes each — `tools/mux_salvage.sh` maps each
  programme's video ordinal → `real20+` (≤4/mux). Chain /tmp/real3_chain.sh gated on real2 build end
  → datasets batches of 5 → REAL3_DATASET_OK. Rationale: HGB gains from regime diversity, not row
  volume; T2MI categories stay skipped (ffmpeg can't demux). Size-gain check coming: model_real8
  (1664 rows) vs model_all28 (~6800) held-out mae.
- **Held-out demo on tsduck content DIVERGED (key finding):** real10@30k: base 34.4 kbps, opt
  79.8→92 (8 iters, growing); real9@18k: base 21.8, opt 44.5→55.6. Bits model systematically
  OVER-predicts on high-temporal-cpx/low-spatial real content (synthetic cpx≈100 encodes at
  500-1000kbps@crf22; real9 true ladder 129kbps@crf22) → allocation picks crfs that fit target
  in-model, reality 2.5×, per-GOP loop re-queries the same biased model → divergence. Features
  don't separate temporal vs spatial complexity enough for out-of-domain transfer. Mitigations:
  (a) **in-domain demos DONE** (model_all28, /tmp/real5_chain.log): loop converges downward
  (real9@18k: 44.5→36.6 kbps over 8 iters; real10@30k: 79.8→65.1) — no divergence, but ends
  ~2× over target: in-domain model ALSO over-predicts bits on tsduck content; per-GOP loop
  can't close a systematic bias. (b) **global multiplicative calibration IMPLEMENTED**
  (GLOBALCAL=1 in run_phase2_loop.sh + --bit-scale in allocate.py: scale=measured/raw-predicted
  total each iter, full re-allocation; bug fixed: SCALE calc ran under bare python3 w/o joblib
  → now $PY venv). A/B (/tmp/globcal_chain.log): real9@18k pinned 44.5 kbps (scale 0.9655),
  real10@30k pinned 79.8 (0.8817) — stops divergence, can't hit target. Root cause of pinning:
  degenerate allocation (model floor 163kb@crf52 > 68kb target → target unreachable IN-MODEL)
  picks uniform grid-max crf, but allocate.py clamps offsets to ±max_delta=12 → encoder caps
  at crf48. FIX 1: degenerate → offsets UNCLAMPED (allocate.py) → iter1 44.5→34.1 real9
  (actuator saturates ~crf40; 18kb target is below actuator floor at BASE_CRF=36).
  FIX 2: BASE_CRF-adapted runs (real9@18k→44, real10@30k→42) pinned at SAME floors →
  **FLOOR DISCOVERY (probe, real9 direct -crf): crf40=94.5, 44=63.5, 48=43.4, 51=34.0,
  52=34.0 kbps — x264 clamps crf52→51; real9's true crf floor is 34 kbps, NOT the 4 kbps
  in the old ladder line (that number was wrong). The actuator reaches crf51 exactly
  (34.1≈34.0). So targets 18k/30k are BELOW the encoder's crf floor → unreachable via
  crf/QP offsets at any base crf (only VBV/ABR goes lower). All 3 loop variants were
  chasing an infeasible target: divergence, 2×-over convergence, floor-pinning are one
  phenomenon. Model floor over-prediction is mild (54 vs 34 kb, 1.6×) and GLOBALCAL
  corrects it (scale 0.74). Above-floor demos (GLOBALCAL=1, converged to ±3% of target):
  **2×2 matrix, target-proximity-to-floor decides outcome** (targets only 1.2-1.3× floor):
  real9@45k (1.3×): held-out mean −8.55, in-domain (all36) −7.96, 3/16 GOPs — LOSS;
  real10@75k (1.2×): held-out +0.59, in-domain +0.73, 8/16, tail −4..−19 — mean WIN at
  −6 kbps. In-domain ≈ held-out gap → NOT a model-transfer problem: near floor all GOPs
  pinned crf46-48, allocation has no dynamic range; baseline 2-pass ABR wins by overshoot
  (49.4 vs 45k target). Original gate win lives MID-RANGE (2-3× floor) where allocation
  redistributes between scenes → mid-range demos DONE (real9@100k, real10@150k, BASE_CRF=36,
  model_all36, GLOBALCAL, /tmp/midrange_chain.log): converged +2% on target; **mean ties**
  (−1.19 / −0.15 vs 2-pass ABR at matched bitrate), 10/16 GOPs won, **tail loses**
  (real10: p05 −6.5, p01 −13.1, min −27.4 — starved-GOP signature). Verdict: on real
  tsduck content at mid-range, learned allocation ≈ 2-pass ABR on mean; needs tail
  protection. **p05-weight lever FAILED** (P05W=0.5, OBJ=mean, /tmp/p05w_chain.log):
  real10 tail WORSE (p05 −6.5→−15.5, min −27.4→−25.0, mean −0.28, 12/16 GOPs won) —
  model protects GOPs it PREDICTS as weak; actual starved GOPs fall outside its p05
  error (±3.7). **HYBRIDCAL (global scale + per-GOP measured update) FAILED — diverges
  UP** (real9 114.9→120k, real10 155.4→163.7, scale 1.03→1.17 rising every iter):
  positive feedback — scale>1 lowers crf → bits up → scale up more (model's flat curve
  under-reacts to crf steps, multiplicative scale over-compensates). Best-encode selection
  rescues matched snapshot (real10 +1.2kbps: mean +0.56, 12/16, min −27.4) but loop
  unstable. Root defect = bits-curve SLOPE → **LINEARCAL** (bits'=a+b·pred per iter,
  /tmp/lincal_chain.log): stabilizes the loop (real9 118.6, real10 159.7, above target;
  fits b≈1.03 real10 / a=8859+b·pred real9) but best encode is still iter1.
  **KEY FINDING (iter8 converged encodes measured vs baselines): the closed loop DEGRADES
  real content** — real9 iter8 mean 75.36 min 66.50 (base 81.00/71.23, at +18% bitrate);
  real10 iter8 mean 73.32 min 19.46 (base 80.64/53.23, at +6.5% bitrate). iter1 (pure
  model allocation) is the best encode in EVERY loop variant: per-GOP updates chase bits
  parity with the model, not VMAF. CONCLUSION: (1) ship 1-pass pure allocation (iter1) —
  on real content ≈ ABR mean, 12/16 GOPs won, tail loss; the loop adds nothing there,
  the synthetic gate win (bd0f31c) stands. (2) Tail lever: per-GOP min-bits floor in
  allocation (structural), not calibration. (3) Loop objective is bits-parity — the
  missing design is VMAF-in-the-loop (measure per-GOP VMAF each iter, nudge offsets by
  measured quality gradient; libvmaf per iter ≈ 30s, feasible).
  (c) more real corpus (salvage clips) shrinks the gap — confirmed by all36 CV gains.
  EXPANSION VERDICT (tasks #5/#6 DONE): 36 clips ≈ 8752 rows, model_all36 bits 0.303/
  vmaf 3.04, held-out ≈ full → expansion generalizes. Demos on real content: mean ties,
  tail loses to ABR at mid-range; gate win (bd0f31c) stands on synthetic; real-content
  win needs the measured-bits tail fix.
- **Salvage outcome (tasks #5/#6):** 11 tsduck categories → real9..real19 (2480 rows; real14
  legit-short 176) + salvaged multi-program muxes → real31/34/35/36 (sky-UK HD, cpx 76-93) +
  real21/24/28/30 (japan DVB-T HD ISDB-T mpeg2) + real94/95/96 (sky-italia HD). 26 real clips
  total. Salvage script lessons: ffprobe csv=p=0 field offsets; 1seg 320x180 passes width≥320
  and fails decode (filter width≥640 OR ==0: ISDB-T HD probes 0x0, decodes fine); find|head-1
  picks decode-failing files (iterate all, cap 4/category); history dedup by cat|file|vid
  (real21/24/25/26 round-4 dupes deleted). japan-nippontv + sky_282E streams mostly corrupt;
  netherlands/spain-astra/hotbird/france-astra dirs empty; T2MI undemuxable.
  Retrain: model_all35 (8496 rows: bits 0.31, vmaf 3.15) + model_ho21 (0.321/3.247). real94/95/96
  turned out content-identical to real34/35/36 (same channels on 10714/12110 transponders) →
  deleted; clean retrain **model_all36** (9 synth + 27 real, 8752 rows: bits **0.3026**, vmaf
  **3.038**, p05 3.731) + **model_ho21b** (real21 out: 0.3198/3.1445). Size-gain verdict:
  all28→all36 CV improved (bits 0.353→0.303, vmaf 3.28→3.04) and held-out ≈ full (ho21b) →
  expansion generalizes, diversity pays.
- End-of-run (user-authorized via /do_upora, one-time): git commit + /savework + /usr/local/bin/sn.sh.


### 1200k closed-loop with clip9-augmented held-out model (c13456789)
base 2-pass ABR 1107.6 kbps, mean 68.79, p05 27.63, p01 18.5, min 9.18.
optloop 1205.9 kbps (+8.9% bits): mean **+9.59**, p05 **+2.58**, p01 −2.17, min **+5.47**, 14/16 GOPs.
vs prior c1345678 run at 1200k (p05 −6.67, p01 −9.32, min −2.29, 12/16): clip9 fixed the tail regime
(the starved-flat-GOP collapse) — p05/min flipped positive. GOP7 (vmaf-head, baseline 88.1) still
starved by optimizer (41.8) — remaining known gap, same as before; all other 15 GOPs ≥ baseline.

### nvenc / strict-CBR results (clip2 @ nominal 619.5 kbps, 30 s)
| encode (30 s)            | kbps  | mean  | p05  | p01  | min  | file MB |
|--------------------------|-------|-------|------|------|------|---------|
| x264 2-pass ABR (baseline bar) | 630.1 | 62.65 | 22.26| 18.43| 13.16| 2.36 |
| **our 1-pass optloop (c1345678)** | 614.1 | **78.41** | 26.07| 18.91| 17.47| 2.30 |
| h264_nvenc 1-pass CBR p7 hq | 760.4 | 69.21 | 27.62| 24.20| 22.14| 2.85 |
| h264_nvenc VBR (-b:v, 2v unsupported) | 730.3 | 68.77 | 27.46| 24.91| 21.67| 2.74 |
| x264 2-pass STRICT CBR (min=max=619.5, bufsize 2×) | 418.7 | 64.65 | 16.87| 11.32| 8.47| 1.57 |

- **nvenc verdict (user ask "worth it?"): NO for quality.** nvenc CBR overshoots +23% over target and
  still lands ~10 VMAF-mean below our 1-pass optimizer; nvenc ≈ x264−20% efficiency. Actuator path is
  driver-blocked (gate re-run 2026-12-06: qpmap 0 vs 1 bits identical, driver 615.78.08 ignores
  qpDeltaMap). nvenc = speed-only niche, not a quality play.
- **strict-CBR verdict (user ask "file size vs our optimization"): CBR pins size to bitrate×duration
  (2.32 MB budget) but x264 underspends it hard on hard clips: −32% (1.57 MB) with tail collapse
  (min 8.47, p01 11.32).** Our 1-pass optimizer uses the same CBR budget (2.30 MB) and wins every
  tail metric (min +9.0, p01 +7.6, mean +15.8 vs strict CBR). CBR is the file-size contract our
  optimizer already satisfies at matched size.

### h265 / av1 baselines (clip2 @ ~620-670 kbps, 2-pass ABR, preset medium/8)
| encode | kbps | mean | p05 | p01 | min |
|--------|------|------|-----|-----|-----|
| x264 2-pass ABR | 630.1 | 62.65 | 22.26 | 18.43 | 13.16 |
| x265 2-pass ABR | 670.9 | 81.00 | 25.55 | 23.77 | 17.99 |
| SVT-AV1 2-pass ABR (CPU, preset 8) | 623.6 | 81.18 | 33.69 | 26.05 | 19.27 |

x265 and AV1 beat x264 by ~+18 mean on this content at matched rate; AV1 ≥ x265 on tail.
Actuator transfer (x264-allocated offsets → x265 qpfile / SVT-AV1 qpf): **BLOCKED at library level.**
`-x265-params qpfile=` → "Unknown option: qpfile" (system libx265.so.199 has no qpfile string —
not compiled); SVT-AV1 `qpf=` needs SVT-AV1 ≥ 2.0, installed libSvtAv1Enc 1.x has no qpf. Encodes
silently ignore the QP files (bitrate identical across base-QP changes — verified with flat qp30/qp50
files: identical size). Enablement path for h265 actuator: source-build x265 (qpfile in param.cpp)
+ SVT-AV1 ≥2.0. The x264 quant_offsets actuator remains the control path.
Offset scale note for future x265 actuator: x265/AV1 QP sensitivity ~6/ctave vs x264 crf 3.2 —
x264-scale offsets (±25) overshoot ~16× in x265 QP space; scale ×0.5 for cross-codec transfer.

## Dispatcher
Workers online: ak, tr4-secondary (i7 offline). No jobs submitted (pertitle has no git commits → dispatch_submit
requires base_commit; commit prd+tools first if delegation is wanted).

## REGIME PIVOT (2026-12-07, user): 1080p+/4K, source 2-30 Mbps, encode 2-8 Mbps
User: "low bitrates - i don't care a fig". Product regime = >720p encodes at 2-8 Mbps.
Low-bitrate floor/loop matrix closed: floor-0.5+GLOBALCAL real9@100k 105.1kb mean -1.19;
floor-0.8 real10@150k 139.2kb mean -2.01 — loop still loses at matched rate on real content
(iter1 pure allocation remains the best encode; ship that).
Sources: fass 1080p files are 0.5 Mbps (too compressed — re-encoding at 2-8M is a no-op).
In-regime sources: tsduck HD originals (france-dvbt2-uhd HEVC 2160p50, uk-freeview 546 h264
1080p25 38.7Mbps mux, usa-atsc mpeg2 1080i) -> tools/gen_hd.sh -> phase1/hd1..hd4.mp4
(hd1 UHD has HEVC decode errors — bonus only). Sky UK/IT muxes are SD/encrypted — dropped.
t_drive CIFS share mounted /mnt/xtra (user's films/TV/MXF masters): tools/gen_share.sh ->
sh1..sh8.mp4 (Aquarela doc, Anora HEVC, Flodder grain, Mr.Nobody WEB-DL, Dexter, 2 JPEG2000
MXF 1998x1080, Enemy). sh6/sh7 MXF decode: check.
crf ladder on hd2 (1080p25 broadcast): crf20=6.9M 22=5.2M 24=4.0M 26=3.0M 28=2.35M 30=1.84M
-> in-regime band crf 20-28; dataset grid 18-36 (tools/build_hd.sh, 12 clips x 10 crfs).
allocate.py: --grid-floor added (default 22; use 18 for hd model — model flat-extrapolates
below training grid). run_phase2_loop.sh: GRIDF env passed to allocate.
NEXT: build_hd.sh -> train.py dataset/real*.jsonl + hd*/sh*.jsonl -> model_hd -> demo
1-pass allocation (iter1, GRIDF=18, GLOBALCAL) vs 2-pass ABR at 2000/4000/8000 kbps on
held-out hd/sh clips. 1-pass is also 2x encode speed at these rates.

## STOP-STATE (2026-12-07 end-of-session)
model_hd TRAINED (models/model_hd.joblib; CV: bits 0.191, vmaf 1.17, p05 1.89; 8 clips
hd1-4+sh1-3+sh5, sh4 HELD OUT). Speed sh4@4M: 1-pass 9.8s vs 2-pass 12.4s (1.26x).
HEADLINE sh4@4000k held-out, bitrate-matched (4028 vs 4039 kbps): mean +0.16, p05 +0.76,
p01 +0.69, min +0.99, 8/16 GOPs — 1-pass learned allocation BEATS 2-pass ABR in regime.
2000k/8000k DONE (hd_tail chain, log /tmp/hd_tail.log). FULL MATRIX sh4 held-out vs 2-pass ABR:
  2000k: 2027.8 vs 2054.4 kbps | mean +0.11 p05 +0.65 p01 +0.86 min +0.35 | 8/16
  4000k: 4028.0 vs 4038.9 kbps | mean +0.16 p05 +0.76 p01 +0.69 min +0.99 | 8/16
  8000k: 8197.0 vs 8064.9 kbps (+1.6% OVER target — win partly from surplus) | mean +0.12
  p05 +0.67 p01 +0.95 min +1.80. -> 1-pass allocation wins all metrics at 2&4 Mbps matched;
  at 8 Mbps wins with surplus (fix: GLOBALCAL iters converge to 8197 from 9217 — needs more
  iters at high rate, or lower BASE_CRF). 1-pass 1.26x faster (sh4@4M: 9.8s vs 12.4s).
model_hd9 trained (9 clips +sh8; CV vmaf 1.17). sh9-11 (Dragnet/Dreamscape/Aphrodite) building.
GRID-FIX (allocate.py --grid-step; GRIDSTEP env): 1 crf ~6% bits at high rate -> integer grid
quantizes rate hit. FINAL MATRIX sh4 vs 2-pass ABR (best-proximity encodes):
  2M:  2027.8 vs 2054.4 kbps (-27) | mean +0.11 p05 +0.65 p01 +0.86 min +0.35
  4M:  4028.0 vs 4038.9 kbps (-11) | mean +0.16 p05 +0.76 p01 +0.69 min +0.99
  8M:  7720.3 vs 8064.9 kbps (-345, -4.3%) | mean +0.03 p05 +0.26 p01 +0.60 min +1.24
  (8M via per-GOP bits-parity loop NITER=8 GRIDSTEP=0.5 model_hd12; GLOBALCAL plateaus at
  fixed-point 8366 — scaled-curve target crossing == measured; per-GOP loop breaks it.)
model_hd12 trained (12 clips, CV vmaf 1.1377 p05 1.78).
FIXED-CRF 1-PASS COMPARISON (sh4, Task #9): fixed crf ladder crf18=9271k 20=6277 22=3916 24=2549
26=1802 28=1340. Fixed vs optimizer (delta=fixed-opt at fixed's rate): crf18@9271 vs opt@8197:
fixed mean +0.17 with +13% bitrate surplus; crf22@3916 vs opt@4028: mean +0.00 min +0.76 at
-2.8% bitrate; crf26@1802 vs opt@2028: fixed mean -0.37 at -11% bitrate. Bitrate-slope
normalized: opt beats fixed-crf at matched rate by ~+0.1 (2M) ~+0.1 (4M) ~+0.6-0.9 (8M).
CAVEAT: sh4 is clean WEB-DL comedy (VMAF 94-97, low GOP spread) -> allocation headroom small;
2-pass ABR loses to fixed crf on this clip (96.35@4039 vs 96.51@3916). Allocation wins where
inter-GOP marginal value spreads (action/grain content) -> rerun on sh9-11 when built.
MXF undecodable (jpeg2000), Sky muxes SD — dropped. Share /mnt/xtra mounted (remount if gone;
sudo password in HANDOFF history: use ! prefix).
NEXT: retrain model_hd12 (sh9-11), more held-out demos (2-3 clips), h265/GPU codec phases (PRD).

## MULTI-FILE MATRIX (2026-12-07, user: "compare on more than one file, at least 5")
Held-out @4M vs 2-pass ABR (model_hd9, clips unseen in training; log /tmp/hd_heldout.log):
  sh9 (Dragnet grain): 4181.6 vs 4047.7 (+134) | mean -0.50 p05 -3.53 min -3.49  -> LOSS, domain gap
  sh10 (Dreamscape):   4231.6 vs 4030.0 (+202) | mean +0.03 p05 -0.34 min -1.36
  sh11 (Aphrodite):    4160.6 vs 4026.4 (+134) | mean +0.14 p05 -0.46 min -1.37
In-domain reruns with model_hd12 (log /tmp/hd_hd12.log): sh9 4090.6 (+43) mean -0.09 min -2.58
(grain loss narrows vs model_hd9; plateau surplus = 0.5-grid quantization at 4M: 0.5crf ~3% bits);
sh10/sh11 in flight. MULTI chain (/tmp/multi.log): sh1,sh2,sh3,hd2 @4M optimizer(model_hd12)
vs 2-pass baseline + fixed-crf ladder crf20-28 nearest-4M -> >=7-file matrix. FIXCMP (gate bug:
grepped empty task-output file; relaunched on /tmp/hd_hd12.log — log /tmp/fixcmp2.log):
opt-vs-fixed deltas = fixed−opt. FINAL MATRIX (README) 8 clips vs 2-pass: sh4 +0.16, sh3 +0.25
(min +2.61), hd2 +0.16, sh10 +0.08, sh1 +0.01, sh11 −0.06, sh9 −0.09, sh2 −0.23 (grid-floor
undershoot: clean clip can't spend 4M above crf-18 model floor -> 3139k). vs fixed-crf: opt wins
mean 5/8, ties sh4; fixed edges opt on sh10 (+0.10 mean, +3.2% bits) and sh9 (+0.90 mean,
+4.57 min, +9.7% bits); sh11 fixed crf26=2685k (−33% rate) loses −1.04 mean. Fixed nearest-4M
lands −43%..+29% off rate; opt lands ±3.4% on 7/8. FIXcmp numbers: sh9 crf26=4486k crf28=3357k;
sh11 crf26=2685k. DONE — matrix closed, README updated, next: commit+push, savework, sn.sh.

BACKLOG (user ideas 2026-12-07, NEXT ROUND, do not start now):
1. VCA-based CBR: VCA per-GOP complexity -> model -> per-GOP QP schedule (qpfile for
   x264/x265, qpDeltaMap for NVENC) = content-aware CBR: exact rate, quality equalized,
   buffer-stable, scene-cut-aware intra scheduling. vca_cuda is GPU-fast, bit-exact verified.
2. Complexity-driven codec parameter switching: profile/rd-level mid-stream switching is
   API-BLOCKED (profile fixed at encoder open; me/subme/rd-level not reconfigurable).
   Feasible: (a) per-GOP psy-rd/aq-strength/qcomp via x264_encoder_reconfig patch;
   (b) segment-level (scene-keyed) profile/preset/tune switching via multi-encode+concat.
       -> DONE 2026-12-08, NEGATIVE (see SEGMENT-SWITCH block below).
3. CBR quality problem is encoder-side first, MUX-side mostly (user, 2026-12-07): ffmpeg mpegts
   video PES interleave bursts (interleave pkt ~7/8 muxrate) + null-packet padding + PCR pacing
   -> decoder buffer oscillates -> encoder VBV QP pumping. Content-aware CBR must schedule against
   mux-paced arrival, not per-frame. (tsduck corpus = this broadcast world; our strict-CBR test
   showed x264 underspends -32%.)
4. A/V drift on long encodes, MUX-side (user, 2026-12-07, 2026-12-08): observed often on
   long-time encodings. Suspect: timestamp/PCR arithmetic over long runs (27MHz clock wrap,
   33-bit PTS), audio sample-rate vs muxrate drift accumulation, PCR pacing vs PES interleave
   (same mux pacing machinery as item 3), re-timestamping in mpegts muxer. Investigate with a
   long (hours) encode + tsduck PCR/PTS analysis, not a short clip. NEXT ROUND.

SEGMENT-SWITCH (backlog 2b) — NEGATIVE (2026-12-08, tools/segswitch_demo.sh, untracked):
scene-keyed multi-encode+concat, per-segment x264 preset from ydif terciles (medium/fast/
veryfast), same -b:v 4000k per segment. sh4 (clean control): VMAF mean 96.18->95.20 (-1.0),
min 91.4->83.1, enc 8.3s->25.9s (3.1x), at -8% rate -> loses every axis; per-cut keyframes +
short-segment ABR overhead dominate any preset-placement gain. sh3 arm VOID (sw.mp4 corrupt:
VMAF ~10 from frame 0, 749/750 frames, +21% rate) — harness since fixed (-nostdin: ffmpeg ate
the TSV stdin in the while-read loop) but sh4 settles it. NOT committed (user: "commit and push
if it wins"). #2b CLOSED.
NEXT (user 2026-12-08, later; queued, do not start unasked):
1. Big README rewrite: all rate-control cases — VBR (default) / CVBR (--maxrate-kbps
   --bufsize-kbits) / strict CBR (--muxrate + margin rules + guard) / optimizer usage per codec.
2. Extend encode range: >=2048p (4K) sources 10-100 Mbps -> 720p outputs 1-3 Mbps. Implies
   model retrain (features after downscale shift out of the trained >720p 2-8 Mbps regime).

NVENC h265 ACTUATOR — WORKING (2026-12-08, user's top priority):
Root cause of "driver ignores qpDeltaMap" was FOUR ffmpeg bugs, not the driver:
1. ctx->qpmap (nvenc.h flag) was NEVER SET anywhere -> entire QP-map path (qpMapMode,
   qpDeltaMap submission) gated off. Fix: set it in nvenc_setup_encoder for H264/HEVC/AV1.
2. qpDeltaMapSize never set (earlier fix, size 0 seen by driver).
3. HEVC map granularity: per-CTB with driver CTB=32 (NOT 64; 64-grid -> driver rejects with
   NV_ENC_ERR_NOT_ENOUGH_BUFFER). The installed nvEncodeAPI header has no ctuSize field.
4. qpDeltaMapSize must be a multiple of 4 (FFALIGN) -> else NOT_ENOUGH_BUFFER (14).
NOTE: ffmpeg_g resolves libs from /usr/local via DT_RPATH (LD_LIBRARY_PATH ignored) ->
after any rebuild run `sudo make install -j 32` before smoke tests.
Verified on sh4 (1080p, 30s), hevc_nvenc:
- constqp -qp 28: off 0 -> 930.3 kbps VMAF 94.13; off -4 -> 1459.4 kbps VMAF 95.70;
  off +4 -> 560.5 kbps. Monotone, map applied.
- vbr -b:v 2000k: off 0 -> 1997.7 kbps VMAF 96.38; off -4 -> 1980.9 kbps VMAF 96.43.
  Rate stays on target (RC compensates) = redistribution actuator, exactly what CBR needs.
NEXT: NVENC corpus (hevc_nvenc crf-grid dataset) + model -> per-GOP loop demo on NVENC.
NVENC CORPUS FIX (2026-12-08): hevc_nvenc has NO -crf private option — ffmpeg silently
ignores it and the encoder runs default VBR 2M. First dataset_nvenc corpus + model_nvenc
were garbage (all encodes pinned ~2000 kbps, flat crf->bits curve). Fix: build_dataset.py
uses -qp for *nvenc* codecs; run_phase2_loop.sh sets CRFOPT=-qp + PRESET=p4 for nvenc.
Corpus rebuild (13 clips, -qp 18..36) + retrain + rerun demos in /tmp/nvenc_fix.log.
NVENC DEMO PASSED (2026-12-08, Task #14): model_nvenc CV mae bits 0.221, vmaf 0.99, p05 1.61.
vs NVENC 1-pass VBR @4M: sh4 4067 vs 4044 kbps, mean +0.06, p05 +0.14, min +0.32;
sh3 4233 vs 4277 (−1.0%), mean +0.07, p01 +1.49, min +1.38. All metrics positive; tail win
on scene-cut content. Smaller than x265 margins (VBR baseline locks rate; clips saturate VMAF).
x265 corpus: DONE (12 clips, 2080 rows, dataset265/). model_x265 (CV mae bits 0.2291,
vmaf 1.0, p05 1.39). Task #12 demo PASSED, big margins vs x265 2-pass ABR @4M:
sh4 4011 vs 4039 kbps, mean +1.07, p05 +1.84, min +2.27, 13/16 GOP wins;
sh3 3979 vs 4024, mean +2.08, p05 +4.68, min +3.68, 16/16 GOP wins.

## Milestone 2026-12-08 — committed 1c5a293 (pushed origin/tsduck-expansion-eval)
Codec ladder status: h264 PASSED, x265 PASSED, NVENC h265 PASSED (actuator = 4 ffmpeg
fixes, branch qpmap-qp-probe, local-only in ffmpeg tree), AV1 = actuator DONE (2026-12-08,
tree commit 49979d6771), corpus running. CPU-only per user: no NVENC AV1 (host GPUs lack AV1).
NEXT unfinished: AV1 phase (actuator + corpus + model + demo, same pipeline); backlog
items 1-4 (VCA CBR, complexity param switching, mux-side CBR, A/V drift mux-side).

AV1 ACTUATOR — WORKING (2026-12-08, Task #15): libsvtav1.c gains `roi_side` option
(branch qpmap-qp-probe, tree commit 49979d6771, local-only — origin is upstream FFmpeg).
qp_probe ROI side data -> qoffset (normalized qd*1000/51) recovered as QP delta ->
per-picture SVT-AV1 ROI_MAP_EVENT (EbPrivDataNode on p_app_private): full-frame segment
seg_qp[1]=delta on 64x64-SB map, start_picture_number=frame counter. Requires SVT-AV1
>=1.6 ABI + CRF/CQP rc (rate_control_mode<=1; VBR rejected at init). Events+maps retained
in a list until close (SVT shallow-copies the pointer, last event stays in force).
Verified monotone, sh4 1080p preset 8 crf28: off -4 -> 2024.8 kbps, 0 -> 1968.1,
+4 -> 1867.6; VMAF mean 96.51 -> 96.56, min 92.76 -> 92.86 at -4.
Gotchas: libsvtav1 PRIVATE "preset" is numeric enc_mode 0-13 — `-preset medium` FAILS
("Undefined constant 'medium'"); use `-preset 8`. build_dataset.py run() had no check=True
-> silent encode failures; fixed. run_phase2_loop.sh: ROIFLAG=-roi_side 1 + PRESET=8 for
libsvtav1. Baseline = libsvtav1 2-pass ABR (works; sh4@4M = 4123 kbps, SVT VBR +3% overshoot;
SVT runs its own gop 161 internally — pipeline treats GOP as 48-frame windows, unchanged).
AV1 corpus (13 clips hd1-4,sh1-5,sh8-11, -crf 18..36, preset 8, gop 48, dataset_av1/):
12/13 jsonl written (hd1-4, sh1-5, sh8-10, 160 rows each), sh11 in progress
(log phase1/av1_corpus.log, watcher on it). USER: after last file -> STOP for machine
REBOOT (no training); on CORPUS_DONE do commit+push + /savework, nothing else.
After reboot: train model_av1.joblib (train.py dataset_av1/*.jsonl --out
models/model_av1.joblib) -> sh4/sh3 loop demos @4M (baselines PRE-CACHED:
phase1/base_sh4_4000_libsvtav1.mp4 4123kbps, base_sh3_4000_libsvtav1.mp4,
vmaf_base_sh4_4000.json, vmaf_base_sh3_4000.json) -> README numbers -> commit/push.
ffmpeg processes must run nice +10 from 2026-12-07 (user rule, in memory).

POST-REBOOT STATUS 2026-12-08 (Tasks #16 done, #17 running): corpus COMPLETE (13/13, 2080
rows, committed 6c5a6ac). model_av1.joblib trained: CV mae bits 0.2759 (log-domain), vmaf
0.5362, p05 0.7489 (models/, uncommitted). Segfault saga: SVT-AV1 4.2.0-rc
svt_av1_enc_send_picture() loads the p_app_private node pointer through a 32-bit
zero-extended stack slot -> any node pointer >4 GiB (plain heap) is truncated and
dereferenced (SIGSEGV); plain encodes survive only because p_app_private==NULL skips the
walk. Fix = tree commit 4871f0342b: one mmap(MAP_32BIT) page per ROI event so
node|evt|map all live <4 GiB; munmap at close. Verified 1/2/5-attach exit 0.
ACTUATOR SLOPE IS FLAT: full-frame segment QP offsets move bits ~1.1%/crf-unit (x264 ~6%/unit)
— SVT's CRF+AQ absorbs uniform segment offsets. Consequence for the loop: per-GOP
measured-bits update only corrects distribution error, so total-rate convergence is
~40 kbps/iter; BASE_CRF MUST be matched to the target rate. Measured sh4: crf20=3814,
crf22=3237, crf24=2944 kbps; sh3: crf20=7833, crf22=6187. Relaunch (av1_demo2.log,
pid 103964): sh4 BASE_CRF=20, sh3 BASE_CRF=26, GAIN=10 GRIDF=18 GRIDSTEP=0.5 NITER=6.
First run (BASE_CRF=24) plateaued at 3129.8 — grid floor capped the lever, undershoot,
not a valid comparison.
ACTUATOR REACH (2026-12-08, measured from demo runs): the loop's lever is the segment-offset
range (allocate max_delta ±12, grid floor), and offsets move bits at the ACTUATOR slope
~1.1%/unit, NOT the CRF slope ~8%/unit the model's bits curve encodes. So total-rate
convergence is ~40-60 kbps/iter and the reachable band is ~±9-13% around BASE_CRF;
GLOBALCAL's scale chases a moving target (0.95->0.83 over 4 iters) and crawls the same.
RULE: pick BASE_CRF within ~5% of the target rate. sh4 base20 (3814): per-GOP loop ->
3932.7 (−1.7% target, −4.6% vs 4123.3 baseline) = WIN: mean +0.27 p05 +0.51 p01 +0.38
min +3.29, 10/16 GOP wins (report in phase1/av1_demo2.log). sh3 base26 (3515) unreachable
(+14% needed); uniform ladder sh3 crf24=4984, crf25=4191 -> relaunch BASE_CRF=25:
converged 4126.8->4013.0 (within 1% at iter5) = WIN: 4013.0 vs 4357.2 baseline (−7.9%),
mean +0.69 p05 +1.55 p01 +1.66 min +3.49, 16/16 GOP wins. AV1 PHASE COMPLETE: README
scores section added (sh4+sh3 table, flat-slope + base-matching note).

SINGLE-COMMAND ONE-PASS UX (2026-12-08, Task #20): tools/optimize.sh — one invocation =
features + auto base-crf (model total = target; use VIDEO frames/25, container duration can
follow audio) + Lagrangian allocation + 1 encode + JSON report (controls applied, per-GOP
pred vs measured bits). allocate.py gains --actuator-kappa: offsets emitted as
(crf-base)/kappa, INTEGER when kappa!=1 — adapters quantize offsets to integer QP deltas
(lrint), so sub-unit offsets VANISH (first run emitted ±0.3 -> all rounded to 0).
AV1 kappa=7.0 (1.1%/unit actuator vs 7.6%/unit crf), others 1.0. One-pass AV1 demos @4M:
sh4 3762.5 vs 4123.3 (−8.7%) mean +0.23 min +3.70 13/16; sh3 3493.5 vs 4357.2 (−19.9%)
mean +0.42 p05 +1.27 14/16 — all metrics beat 2-pass ABR. Landing rate = model total-bias
(−6%..−13%); loop closes to 1% when needed. README subsection added.
CBR/VBV MODE (2026-12-08, Task #21): tools/vbv.py = leaky-bucket simulation at GOP
boundaries (B_i = B_{i-1} + target·gop/fps − bits_i, 0≤B≤bufsize) + offset repair
(overfull->lower QP, underflow->raise QP; integer-snap when kappa!=1; signs were
inverted in the first version -> runaway, fixed). optimize.sh CBR mode
(--maxrate-kbps/--bufsize-kbits): encode with -b:v target + maxrate/bufsize, offsets
zero-meaned (level = encoder's, offsets = shape). run_phase2_loop.sh: MAXRATE env ->
ABR+VBV encodes, zero-mean offsets, b:v calibration loop (BVK).
CONTROL FINDINGS (measured, x264 @4M): per-GOP measured-bits loop plateaus ~3050
(VBV couples GOPs, per-GOP targets non-stationary); crf GLOBALCAL plateaus ~3400
(model curve VBV-blind); x264 1-pass VBV pins average at 81%/89%/94% of maxrate for
1s/2s/4s buffers, b:v saturates under tight VBV (b:v 8000k @1s buffer -> 3270 = same
as 4000k). Correct CBR controller: maxrate 1.12x target + bufsize 2.24x + b:v
calibration (2-3 iters) + zero-mean learned offsets.
RESULTS vs 2-pass ABR+VBV baselines (base_sh*_4000_libx264_cbr): sh4 loop 3986.9
(−0.3% of target) vs 3902.2, mean +0.11 p05 +0.16 p01 +0.59 min +1.10, 10/16 GOP
wins, peak 41.0 vs 52.1 Mbps; sh3 loop 3995.4 (−0.1%) vs 3903.4, mean +0.55 p05
+1.06 p01 +0.89 min +1.96, 13/16, peak 34.7 vs 41.4. One-pass CBR: sh4 3223.2,
sh3 3290.1 — VBV-clean (0 residual violations, 0 encoder warnings), ~81% landing
(conservative pin side). README CBR section added.
FALLBACK/STRICT (2026-12-08, MVP gap #2, PRD 13.2/19, acceptance 8/11): optimize.sh
gains --fallback heuristic|encoder_default|error, --strict, --device auto|cpu.
Model invalid/missing: error/strict -> exit 3 ("refusing to pretend"); heuristic ->
zero offsets on the SAME actuator wiring (BASE auto pinned to 23, model bisection
skipped); encoder_default -> plain encode, no -vf. device=cpu + *nvenc* -> exit 2
(GPU-only, explicit rejection, never silent). Strict verification is on the
BITSTREAM: ffprobe frame=qp is empty for h264 (qp is a decoder private export_qp
option), so per-GOP control is certified by encoding a PROBE pattern (alternating
+/-AMP offsets, AMP=3 for 1:1 actuators, AMP=4 for flat AV1) vs a zero-offset
baseline with the SAME -vf wiring, correlating per-GOP log bit-ratios with the
pattern; corr<=0.4 -> exit 4, no pretending.
STRICT FINDINGS (measured): zero-offset ROI == no-ROI byte-for-byte (AV1 14303188 B
identical) — the ROI path is a no-op when offsets are 0; product offsets are often
tiny (AV1 1.1%/unit vs 1-3% SVT cross-GOP rate-control coupling noise at gop=48:
product-vs-baseline corr 0.29-0.35 < 0.4) -> verification moved to the strong
pattern probe. libvpx-vp9 has no ROI adapter -> probe bits flat -> exit 4 (correct).
Test matrix: T1 model-missing+error exit 3; T2 heuristic exit 0 (report
fallback:heuristic); T3 encoder_default exit 0; T4 strict+model-missing exit 3;
T5 strict+libx264 exit 0 controls_applied:yes; strict+libx265 exit 0 yes;
strict+libsvtav1 sh4/sh3 exit 0 yes (probe ±4 clears the coupling noise; product
offsets ±1 do not); strict+libvpx-vp9 exit 4; T7 device=cpu+hevc_nvenc exit 2;
T8 device=cpu+libx264 exit 0 (exposes x264 one-pass +85% landing: model flat
slope at crf<20, loop calibration is the fix). Report JSON gains fallback +
controls_applied fields. README fallback/strict section added.
SCENE-CUT-AWARE GOP BOUNDARIES (2026-12-08, MVP gap #3, PRD 8.3, acceptance 2) —
IN PROGRESS, NOT COMMITTED:
Built: tools/scene.py (scdet detection -> hard/gradual classification + confidence
log -> bounds: split at hard cuts, anti-strobe merge of <gop_min segments by lowest
cut score, gop_max grid cap; mode on|off|auto); vf_qp_probe.c gains cuts= option
(segment index by boundary frames, sorted, monotone seg pointer) — ffmpeg rebuilt
-j 32 OK; extract_features.py --bounds (bisect grouping, "len" per GOP);
allocate.py + vbv.py + optimize.sh auto-match use per-segment lens (fixed mode
regression: identical offsets to pre-change run — lens refactor is a no-op there);
optimize.sh --scene-cut on|off|auto: scene.py -> bounds.json -> extractor --bounds
-> qp_probe cuts= -> -force_key_frames at cut timestamps -> report scene_cut field;
strict gopbits/report meas group by bounds.
VERIFIED: sh4 detection 6 cuts (5 hard conf .79-.87, 1 gradual .38), 12 GOPs vs 16
grid, f=11 flash merged (anti-strobe), segments [63,53,48x3,91,48x4,76,48,83];
forced I-frames land at ALL bounds (ffprobe: 0,2.52,4.64,...,26.68 + x264's own at
0.44). Fixed mode unchanged.
ROOT CAUSE of the sign flip (FOUND + FIXED): CUTSUF passed bounds[1:] to qp_probe
but extract_features/report bisect over bounds INCLUDING 0 -> filter segment index
trailed allocation index by exactly 1 (pulse test: +4 on segment 3 diverged packets
at frame 212 = segment 4; 49 frames, I-frames identical between encodes so not a
keyframe effect; FK on/off gives corr -0.869/-0.87 -> forced keyframes innocent).
Fix: cuts = ALL segment-start frames incl. 0 (filter loop already handles it).
AFTER FIX: scene+strict x264 sh4 exit 0, controls_applied yes (5621 kbps), report
scene_cut field {mode, bounds, segments, cuts}. Fixed mode regression still exact.
sh4 QUALITY CHECK (honest, one-pass x264 both, 25fps): scene 5621 kbps vs fixed
5456 kbps, mean VMAF 96.85 vs 96.98 (d -0.13, p05 94.38 vs 94.73) — on UNIFORM
content (complexity 67-78, ratio 1.17) alignment gains ~0 and 12 forced keyframes
COST bits; cut-aligned frames (+-6f) improved 7/12 (+1.32, +0.67 best). Scene mode
value is content-dependent. sh3 RESULT (spread 56-82): scene 5250.7 kbps vs fixed
5006.4 (13 forced keyframes = +4.9% bits), mean VMAF 93.16 vs 93.38; cut-aligned
windows positive 10/13 (best +0.91) — net no-win on this corpus (moderate
heterogeneity, few cuts), local cut effect real and positive. Corpus candidates
for the win regime: clip2 (ratio 5.0), real5 (66). Pre-commit gates green:
scene+strict x264 yes, fixed strict yes (offsets bit-identical to committed
matrix), fixed non-strict regression exact. README scene section added
(mechanism, cuts-incl-0 gotcha, honest quality note). ffmpeg tree: cuts option
committed local-only on qpmap-qp-probe.

## Milestone 2026-12-08 — media-correctness sweep (PRD 20, acceptance 10) — last MVP gap CLOSED

tools/verify_media.py (new): decode-pass clean, frame count preserved, PTS
monotone, source-relative gap check (source-inherent VFR/TS discontinuities
pass through; encoder-introduced gaps fail), duration ±1.5f, w/h/pix_fmt hard
check, encoder-log marker scan; wired into optimize.sh (report.media + strict
exit 5). media_sweep.sh results, all through the strict gate: 25p/29.97/59.94
(360f@6.006s), 10-bit (no pix_fmt downgrade), 4:2:2, burned box, fade+white
flash, 50i interlaced, VFR (warn-only by design), MPEG-TS 8s pts discontinuity
preserved, phase1 committed artifacts (x264-CBR/loop/NVENC/SVT-AV1, 750f clean).
A/V sync via recommended `-c:a copy` mux: start diff 0.000s, dur diff 0.000s.
Negative controls FAIL correctly (truncated→exit 1 clean line — verifier had a
crash bug here, fixed; half-res→geometry violation). Verifier also caught its
own over-strict gap rule on the TS case → made source-relative. Documented
limits: HDR metadata pass-through unchecked, field flags not bit-verified,
long-stream acceptance leans on 750f artifacts.
MVP gaps: ALL CLOSED. Backlog (user's call): complexity-driven param switching,
mux-side CBR, A/V drift mux-side.

## Milestone 2026-12-08 — backlog #3 mux-side CBR (tools/ts_arrival.py + --muxrate)

tools/ts_arrival.py: 188B TS parser — null structure, ES 1s-window kbps,
decoder-buffer occupancy (muxrate-paced arrival vs consumption-at-PTS; PTS
marker bits '0011'/'11'-flag layout, B-frame sort before searchsorted —
ground-truthed vs ffprobe). optimize.sh --muxrate K: mpegts mux + audit +
oversubscription guard (measured >= muxrate -> flag + suggested minimum).
Measured (x264 sh4 30s): muxrate guarantees average only; padding CLUMPS at
big margin (12% margin: 6.7s null desert; 2.6% on open ABR: 2.2s); occ swing
tracks vbv-bufsize (2M->8M: 279->521kB) not muxrate; good regime VBV+2.5%
margin: osc ~280-300kB (product path --maxrate-kbps 4000 --bufsize-kbits 2000
--muxrate 4100: 301kB). Verdict: muxer paces by estimate not clock, encoder
never sees mux arrival = no feedback loop; product stance = bounded-margin
CBR, documented in README. User called it "a very hard one" — agreed, and the
hard part is quantized above. DECISION (user 2026-12-08): closing that loop
(rate-control surgery / mux-paced feedback) is PARKED — separate project, much
later; do NOT propose it in backlog rounds. Backlog #4 (A/V drift long-encode)
was started 40min source, STOPPED by user this turn (still open); #2b
segment-level param switching = next.

## Milestone 2026-12-08 — 4K extension (task #26): --scale + dataset4k + model_4k720 (x264)

User regime: >=2048p sources 10-100 Mbps -> 720p 1-3 Mbps outputs. Done for x264.
- optimize.sh new flag `--scale WxH`: one near-lossless crf8 proxy at target size
  (<outdir>/proxy_TAG_WxH.mp4, cached); scene.py + extract_features + verify_media run on the
  PROXY (frame count/PTS 1:1 with the scaled output — gate needs no surgery); encode + both
  strict probe encodes prepend "fps=25,scale=W:H:flags=area,format=yuv420p," to qp_probe VF;
  encoder_default fallback keeps the scale prefix. Implies 25 fps normalization. Regression-
  tested old path (sh4@4M media OK 750f).
- Corpus tools/gen_4k.sh -> phase1_4k/ (sources) + phase1_4k720/ (work copies, crf8) + probe.
  uhd1-4: France DTT TNT UHD mux HEVC 4K@50 20.6 Mbps (26.4h TS); stream-copy cuts start
  mid-GOP (35 corrupt head frames) -> re-cut decode-seek x264 crf10 4K (near-lossless,
  honestly labeled in README); windows come out 26.6s (665f -> 14 GOPs). uhd5: 2nd UHD mux
  33.2 Mbps clean copy. co1-3: 4K BluRay rip 6.4 Mbps — REAL but OUT-OF-REGIME bitrate (anchor).
  sy1-4: synthetic ~45 Mbps (incl. 5-scene-cut montage). All 12 decode CLEAN.
- tools/build_4k.sh "20,22,...,38" -> dataset4k/; first-round CV looked fine (1840 rows) BUT the
  first demo exposed 4/12 cells PINNED at search floor crf14 (3 Mbps hard content needs crf<20;
  20-38 model extrapolated, pred under bits: uhd5 pred1636 vs meas2151) -> built crf 12,14,16,18
  rows too and merged: dataset4k/ now 12 jsonl, band 12-38 covers 1-3.5 Mbps; optimize.sh
  auto-search floor 14->12. STILL step-2 then: staircase effect (see block below) forced the
  FINAL corpus: odd crfs 13..37 filled too -> dataset4k/ = 4968 rows, crf 12-38 step 1.
- models/model_4k720.joblib (train.py, final on 4968): CV mae bits 0.174 / vmaf 1.1281 /
  p05 1.4896. tools/offregime_eval.py (NEW): model_hd12 on same rows = 1.0103 / 4.7807 / 5.2291
  — ~3.5-6x worse (bits mae ~1.0 in log space ~ 2.7x bitrate error). Verified staircase gone:
  uhd5 pred-total smooth 3602/3047/2619k @crf 15/16/17 (was flat 3117k across 15.5-17).
  Dedicated-regime-model requirement now MEASURED, not assumed.
- tools/run_4k_demo.sh: uhd1/uhd5/sy2/sy3 x 1000/2000/3000 kbps; opt (--scale from 4K source)
  vs x264 2-pass ABR through IDENTICAL scale chain; VMAF ref = crf8 work copy.
- STAIRCASE FINDING (step-2 corpus, final model, 8 cells measured before corpus re-fill):
  HGB predicts piecewise-CONSTANT in crf between training points -> with crf grid step 2, the
  pred-total is a staircase with +-20-40% steps at the low-crf end (uhd5 @15.5-17 all predict
  3117k). Effects measured: auto-match plateau-pinned (uhd5_3000 searched crf15.5, true curve
  @16 = 3014k); allocator picked uniform +2.5 offsets it PREDICTED as 2567/2282k, measured
  2545/2144 (sy2/uhd5 @3000 -> -15%/-28% landings); sy3_3000 landed +52%. In the gentler part
  of the curve the same mechanism was harmless: uhd1 1000/2000 landed +11%/+8%, VMAF deltas
  +0.63/+0.15 mean vs 2-pass. FIX: filled odd crfs 13..37 (step-1 corpus, dataset4k_ext2 pass)
  -> retrain -> full re-run of all 12 opt arms + strict cert. HD regime (22-52 step2) escapes
  because 6%/unit slopes make +-6% plateaus at its targets.
- FINAL DEMO (step-1 model, 12/12 cells, vs 2-pass ABR same chain, VMAF ref crf8 work copy):
  flat content parity (uhd1/sy2: |dmean|<=0.13, landings -5..+4%); uhd5@3000 = parity quality at
  -28% bitrate (landing miss -30% via allocator over-trim at base16 — efficiency win, off spec);
  sy3 5-cut montage = home turf: dmean +1.48..+2.00, dp05 up to +5.88, dmin up to +18.87, but
  landing +35..+47% there (content-correlated total-bits bias; margins are an upper bound).
  dp05 positive 9/12. Full table in README "Scores — 4K input".
- Strict cert from 4K (uhd1@2000 --strict --scale, final step-1 model): exit 0, controls_applied
  yes (offsets probe-verified), media gate clean (665f, 0 decode errors). Landing 1925k = -3.8%
  vs target (progression: +14.4% band-ext -> +9.6% -> -3.8% after step-1 fill — the staircase
  fix also fixed the landing bias). Closed loop still the tool for <=1% specs.
- README: new "Scores — 4K input" section (+ --scale in flags/model tables; Scope & limits
  updated: 4K x264 now IN regime; x265/NVENC/AV1 4K corpora = next step if user wants).
- Gotchas kept: -nostdin+</dev/null everywhere (stdin trap), nice +10 on all ffmpeg,
  TNT26 mid-GOP cuts NEVER stream-copy, rtk echo lies -> verify writes on disk.

## 2026-12-08 — tools/test.sh: one-command A/B (user request)
- tools/test.sh: same source trim encoded TWICE — OUT1 = plain 2-pass ABR,
  OUT2 = optimize.sh. Fair A/B via shared near-lossless pre-cut (x264 crf8,
  -ss/-t decode-seek, orig res/fps); downscale+fps=25 engages only when src >
  --target-resolution, identical chain both arms, never upscales. Model pick:
  h264+scale→model_4k720, h264 plain→model_hd12, h265→model_x265, av1→model_av1
  (+ stderr NOTE: x265/av1 scaled = off-regime, no 4K corpus).
- CLI: --input-file --output1 --output2 --target-bitrate (kbps or 2M) --target-
  resolution WxH --h264|--h265|--av1 --tbeg --duration. Exit 2 on bad args.
- Smoke-tested 4/4 branches (all outputs decode, frame counts match):
  h264 4K→720p 8s@2000: plain +3.2%, opt +17.0% (5 GOPs = loose landing, honest);
  h265 scaled 4s@4000: opt −64% base_crf floor-pinned 12.0 (off-regime as warned);
  av1 scaled 4s@4000: opt −31% (same cause); h264 no-scale 4s@3000: opt −9.0%
  (in-regime; plain ABR −26.6% on the tiny 4s window).
- Fixed during smoke: mktemp template `$XXXXXX` expanded as var under set -u.

## IN PROGRESS 2026-12-08 — 4K corpora for x265 + AV1 (user request)
  STATUS: build STOPPED by user 18:59 (~47 min in, no jsonl written yet; 890M stale
  work dirs in dataset4k_x265/). Resume: re-run tools/build_4k_codec.sh as below.
  UNCOMMITTED at save time: tools/test.sh (4K x265/av1 model wiring), tools/
  build_4k_codec.sh (new), HANDOFF.md. Committed/pushed tip = 3583949 (test.sh v1).
- Background job bypbozg7w: tools/build_4k_codec.sh libx265 medium crf 14-40 step 1
  -> dataset4k_x265/, then libsvtav1 preset 8 crf 16-52 step 1 -> dataset4k_av1/.
  Same phase1_4k720 work copies as dataset4k; -P4, resumable, log /tmp/corpus4k/all.log.
- Bands from measured probe (not guessed): 1-4 Mbps needs x265 crf ~17.5-34,
  AV1 p8 crf ~19-48.5 across uhd1/co1/sy1; step-1 grid from day one (staircase).
- NEXT after builds: train models/model_4k720_x265.joblib + model_4k720_av1.joblib
  (train.py dataset4k_X/*.jsonl --out ...); offregime_eval.py old-vs-new; rerun the
  failing smoke cells (sh4->720p h265/av1 4s@4000: was -64%/-31%); test.sh already
  rewired to pick the new models w/ fallback; README + commit/push on user OK.
- PIVOT (user): encode on RTX 3080 Ti -> h265 path = hevc_nvenc (test.sh --h265,
  baseline 1-pass VBR p4; AV1 stays CPU, 30-series has no AV1 NVENC; training stays
  CPU HGB — GPU MLP lost to HGB).
- NVENC corpus DONE 12/12 (dataset4k_nvenc, qp 14-42 step1, 5336 rows);
  model_4k720_nvenc CV bits .2216/vmaf 1.110/p05 1.563; offregime old nvenc model:
  bits mae 1.0119 (4.6x worse) — proves the -64% landing cause.
- BAND GAP FOUND (measured): sh4(1080p action)->720p @4000k needs qp ~11; band
  14-42 pinned base_crf at search floor 12 -> still -49%. FIX: fill qp 8-13
  (dataset4k_nvenc_low, task b5rel0i4t) -> retrain on BOTH dirs -> rerun cell.
  uhd1@2000 cell: +28.6% (in-band, 5-GOP loose landing).
- Contention finding: extract_features (signalstats) dies under multi-clip load
  (ffmpeg exit 1, stderr hidden by build_dataset.run()); co* clips survive, uhd/sy
  fail. Fix = tools/fill_corpus.sh multi-pass -P2 self-healing fill. AV1 at 5/12
  (task bk6tyyrps).

## PROGRESS 2026-12-08 late — floor fix + cell reruns + action-corpus extension
- optimize.sh auto-match SEARCH FLOOR now codec-dependent (case "$CODEC": nvenc 8.0,
  svtav1 16.0, x265 18.0, x264 12.0 = each model's trained band bottom). Measured
  effect sh4->720p 4s@4000: landing -50.3% -> -20.7% (base crf 18, pred 4534 vs
  meas 3174; plain ABR +0.4%). VMAF vs near-lossless ref: opt 97.92 @3174k vs
  plain 98.12 @4015k (-21% bitrate for -0.19 VMAF).
- REMAINING sh4 gap = CONTENT-regime, not band: corpus is 4K-sourced clips only
  (co/sy/uhd); 1080p-action->720p @high-qp corner over-predicts bits ~1.4x.
  FIX IN FLIGHT: dataset4k_nvenc_action (sh1-5 scaled 720p crf8 in phase1_720act/,
  qp 8-42, 3080 Ti via CUDA_VISIBLE_DEVICES=1, task bde8nrhcp) -> retrain v3 -> rerun.
- Demo-scale cell uhd1 4K full 26s ->720p @2000 NVENC: opt +1.9% (2038.5k, pred
  2132.9) vs plain ABR +10.9% — floor fix + full-band model lands on target.
- AV1 corpus: fill resumes self-healing (tasks bk6tyyrps->b04zrb244), 9/12 at 23:2x
  (uhd2-5 in flight). NOTE: fill_corpus wrapper "exit 0" is the trailing tail, not
  the fill — check FILL_COMPLETE line, not task exit.
- fill_corpus.sh gained optional 6th arg CLIPDIR (default phase1_4k720).
- UNCOMMITTED: tools/test.sh (post-v1 wiring), tools/optimize.sh (floor), tools/
  fill_corpus.sh, tools/build_4k_codec.sh, HANDOFF.md. Tip = 3583949.

## 2026-12-09 — v3 retrain + corner diagnosis; COMMITTED b69447b (origin)
- Action corpus 5/5 via SERIAL fill (JOBS=1 arg added to fill_corpus.sh): 0-byte
  NVENC encodes + extract_features exits are contention-only (fail under -P2 load,
  succeed standalone, measured). Serial = converges.
- model_4k720_nvenc v3: 9240 rows (main+low+action), CV bits 0.2084 (v2 .2228).
- sh4->720p cells with v3: 4s@4000 -21.4% (per-GOP: 2/3 GOPs exact, easy GOP3
  285-pred vs 47-meas = 6x over-pred on low-complexity/low-qp corner);
  full-30s@4000 -38.1% (model UNDER-predicts bits at low qp on 1080p-action:
  pred@15 ~ meas@18, ~1.4x) -> auto-match picks crf 15, lands 2475k.
  Framing for README: on this hardest cell the optimizer spends 21-38% under
  target with near-equal VMAF (97.92@3174 vs plain 98.12@4015); exact-4000 needs
  better low-qp corner feature coverage (known frontier, NOT a band gap — action
  corpus covers qp8-42; feature space under-weights 1080p->720p scaled detail).
- model_4k720_av1 trained (12/12, 6808 rows): CV bits 0.3405; cell -31%->-14.5%;
  residual = band floor (base pinned crf16 = corpus bottom); low-band fill
  (crf10-15, sh1-5) in flight -> retrain + rerun.
- 1-pass comparison (user: optimizer is 1-pass, compare 1-pass): uhd1 26s@2000 nvenc
  opt 93.96@2039k vs 1p-VBR 93.71@2218k (−8% bits, +0.25 VMAF); uhd1 av1 opt 95.39@2071k
  vs 1p-VBR 93.55@2026k (+1.84 VMAF), vs 2p-ABR 94.86@1983k (+0.53); sh4@4000 av1 opt
  97.77@3226k vs 1p-VBR 98.19@4704k (−31% bits; 1-pass overshoots +17.6%). README table
  updated with these. Verdict: optimizer NOT worse on 4K — wins both axes on demo cells;
  deficit is under-target landing on short high-target action windows only.
- COMMITTED b69447b + 56ca342, pushed origin (pertitle_encoding) tsduck-expansion-eval.
  ffmpeg_cbr: stray branch there needs UI-side default-branch flip to delete (CLI
  can't delete default branch, gh absent); remote removed locally.
  UPDATE 2026-12-09: gh IS installed (/home/andrei/bin/gh, authed suedenglehem);
  gh api shows ffmpeg_cbr has only `main` now -> stray branch gone. /dd2/andrei/hft.txt
  (user's "gh token" path) does NOT exist; closest is /home/andrei/hft.tok = HF token
  (hf_f..., not GitHub). gh's own token (gho_, repo scope) is what release scripts use.

## 2026-12-09 — STATIC RELEASE of ffmpeg + qp_probe (task #32, in flight)
- Goal (user): "make static release of ffmpeg with this new add-on". Add-on =
  ffmpeg-src branch qpmap-qp-probe (libavfilter/vf_qp_probe.c incl. cuts mode,
  + uncommitted doc/libsvtav1 roi_side/mpegtsenc edits).
- Method: reuse the proven docker static pipeline in /dd2/andrei/ffmpeg-docker/build
  (all deps static .a, shadow pcs, $ORIGIN/lib RUNPATH, NEEDED gates; build15/16 GREEN).
  New files: build/ffmpeg-src-qp/ (source export: git archive HEAD + git diff applied),
  build/ffmpeg-src-qp.rev, build/build_ffmpeg_qp.sh (= build_ffmpeg2.sh minus
  git-clone/install_vca/--enable-libfdk-xhe-aac/--enable-cuda), build/static-qp.Dockerfile
  (= static.Dockerfile, last 4 lines swapped), build/build_static_qp.sh (host driver
  -> build/static-qp/), build/release_static_qp.sh (tag qp-static-vN, asset mode
  >100MB, GITHUB_TOKEN=$(gh auth token), repo sm_75_120 = jrottenberg-ffmpeg-sm_75_120).
- Preflight verified: tree configure supports cuda-nvcc/cuvid/nvenc/libnpp/whisper/
  xevd/svtjpegxs (fdk-xhe-aac NOT -> dropped; --enable-cuda not in help -> dropped);
  test_ld glob patch target present; whisper 1.7.6 in image >= af_whisper.c's >=1.7.5.
- Build GREEN after 3 fixes: (1) apt libsdl2 404 (mit.edu lags its index ->
  Canonical-first + fallback), (2) bare -lmp3lame token (this tree's configure:7398
  uses check_lib, not pc; master uses pc) -> config.mak .a pin + gate extended,
  (3) bundled CUDA-12.8 compat libcuda fails cuInit on 615.78 driver
  (CUDA_ERROR_SYSTEM_DRIVER_MISMATCH, measured) -> release ships NO libcuda in
  lib/, system driver libcuda used (CUDA-12.8 runtime is minor-ver-compatible
  with 12.x+13.x drivers). All in build/build_ffmpeg_qp.sh + build_static_qp.sh.
- VERIFIED: NEEDED = glibc family + libstdc++ + libcuda only, RUNPATH $ORIGIN/lib;
  qp_probe in -filters; smoke encodes x264/NVENC(3080Ti)/AV1 all complete with
  "offsets loaded / qd applied"; full optimizer cell uhd1@2000 nvenc via static
  binary: 1979.6 kbps vs 2000 target (pred 2026.7) = on-target.
- tools/optimize.sh: added FFBIN/FPBIN env override (default unchanged = tree ffmpeg_g).
- PUBLISHED: release qp-static-v1 on suedenglehem/jrottenberg-ffmpeg-sm_75_120,
  asset ffmpeg-qp-static-x86_64-linux-gnu.zip 137,100,785 B upload-verified
  (gh auth token as GITHUB_TOKEN). Stage: build/static-qp/ (SHA256SUMS regenerated,
  RELEASE-QP.md notes). Staged libcuda removed from lib/ (see fix 3).
- NOT committed (ffmpeg-docker + pertitle working trees) — commit on user OK.

## 2026-12-09 late — release moved to pertitle_encoding + source tree copied here
- User: "your repo is https://github.com/suedenglehem/pertitle_encoding". Release
  qp-static-v1 created THERE too (gh api, asset-mode): tag on 042a3db, asset
  ffmpeg-qp-static-x86_64-linux-gnu.zip 137,100,785 B state=uploaded, published
  04:17:20Z -> https://github.com/suedenglehem/pertitle_encoding/releases/tag/qp-static-v1
  jrottenberg copy DELETED per user (release + tag, 2026-12-09).
- Source tree COPIED into this repo: /dd2/andrei/pertitle/ffmpeg-src-qp/ (115M,
  exact export the static build used: ffmpeg-src HEAD bd9ecd48f2 + uncommitted diff).
  Future qp_probe source work happens HERE, not in ffmpeg-docker/ffmpeg-src.
- ffmpeg-docker state (answer to "did you patch sources there"): YES — the add-on
  lives in ffmpeg-docker/ffmpeg-src branch qpmap-qp-probe (commits 051715e757 nvenc
  qpmap+qp_probe, 49979d6771 svt-av1 roi_side, 4871f0342b roi_side, bd9ecd48f2 cuts)
  + uncommitted doc/encoders.texi, doc/muxers.texi, libavcodec/libsvtav1.c,
  libavformat/mpegtsenc.c edits. ffmpeg-docker main only has build scripts (6d96522,
  pushed). Nothing deleted there.

## 2026-12-09 — x265 4K corpus DONE (task #31)
- dataset4k_x265: FILL_COMPLETE 12/12 (pass 2), crf 14-40 step 1, 4968 rows.
- model_4k720_x265: CV bits 0.2282 / vmaf 1.203 / p05 1.659. Old model_x265 off-regime
  on these rows: 0.9752 / 5.065 / 6.049 (4.3x) -> models/model_x265_offregime.json.
- optimize.sh floor: libx265 now scale-aware (14 with --scale = corpus bottom; 18 for 1080p).
- Validation cell uhd1 4K->720p @2000 (libx265, new model): measured 1960.3 kbps (-2.0%,
  pred 1994.9). A/B: optimizer 92.68 VMAF @1960 vs 2p-ABR 94.95 @2005 vs 1p-VBR 95.08 @2754
  (+37.7% overshoot). Honest read: on-target landing, quality -2.3 VMAF behind both
  baselines on this cell (x265 uniform RC = least actuator headroom). README updated
  (table row, CV para, A/B row, floor note, Scope).
- UNCOMMITTED: dataset4k_x265/, models/model_4k720_x265.joblib, models/model_x265_offregime.json,
  README.md, tools/optimize.sh (floor). Commit on user OK.

## 2026-12-09 — x265 ROI actuator crash FOUND + FIXED (x265 vendor patch)
- Symptom: qp_probe+libx265, preset medium (aqMode>0), any nonzero offsets -> SIGSEGV
  (memcpy in Encoder::encode, dest 0x20 = NULL m_quantOffsets, len 14272) or 0-frame
  silent output; zero offsets safe; ultrafast "safe" only because aqMode=0 -> ROI skipped
  (actuator inert). Reproduced on x265 3.5 AND 4.2; all CRFs; bframes/lookahead irrelevant.
- ROOT CAUSE (x265 library bug, proven with -O0 debug build): Frame::create allocates
  m_quantOffsets only when the first input picture behind that Frame carries quantOffsets.
  Frames created behind a NULL-offsets input are recycled via m_dpb->m_freeList; when one
  later serves an input WITH offsets, encoder.cpp:1792 memcpys into m_quantOffsets==NULL.
  (x265.h doc: offsets per 16x16 block / 8x8 when qg-size 8; ffmpeg set_roi sizing OK.)
- FIX: patched x265 4.2 (vendor/x265/Multicorewareinc-x265-73cb90a): allocate m_quantOffsets
  on demand in the freeList reuse branch + NULL-guard the memcpy + frame.cpp destroy() NULLs
  m_quantOffsets after delete[]. Patched sources + notes: vendor/x265/roi-fix/.
- Host change: x265 4.2 built from source -> /usr/local (libx265.so.217, X265_BUILD 217);
  ffmpeg-src RECONFIGURED with --extra-cflags='-I/usr/local/include -I/usr/local/cuda-13.0/include'
  --extra-ldflags='-L/usr/local/lib -L/usr/local/cuda-13.0/lib64' (full configure line saved
  in /tmp/ff_conf.sh) and rebuilt+installed; sudo ldconfig run. ffmpeg_g now links 217.
  System ffmpeg (/usr/bin, links /usr/lib 3.5) untouched.
- Validation: full 26s 4K->720p qp_probe encodes crf 18/22/26 exit 0, 648 frames, decode
  clean (0 cu_qp_delta / ref warnings). Actuator live: offsets 0 vs +2 at crf22 = -21.4% bits.
- ALL 14 range cells DONE + aggregated (range_agg.py); README 4K range table added:
  x265 @1000 opt 1325.6 kbps (+32.6%) VMAF 79.89 vs plain 77.14; x265 @3000 opt 1964.7
  (-34.5% undershoot) VMAF 80.69 vs plain 80.22. Landing bias at range edges = model
  corpus band, not actuator. VMAF min=0.00 in all cells = ref/dist tail-alignment artifact.
- 4K range cells so far (phase1_4k/range_agg.py): nvenc @1000 opt +28.6%/74.97 vs plain
  +10.4%/73.55; @3000 opt +4.9%/81.23 vs plain +6.5%/81.17. av1 @1000 opt +6.7%/85.58 vs
  2p 84.74 vs 1p 78.51; @3000 opt +4.1%/87.86 vs 2p 87.50 vs 1p 80.82. NOTE: all VMAF min
  = 0.00 (tail-alignment artifact of ref-vs-dist length; flag in README table).
- qp-static release v1 ships the BROKEN x265 ROI path -> rebuild qp-static-v2 on
  pertitle_encoding with patched x265 4.2 (static: bundle libx265.so.217) after cells land.
  IN PROGRESS (2026-12-09): static-qp.Dockerfile gained a layer (COPY x265-roi-fix +
  build_static_x265qp.sh) building patched x265 4.2 static in-container + re-pinning
  shadow x265.pc; build_static_qp.sh running; then smoke test + release v2 (TAG=qp-static-v2
  REPO=/dd2/andrei/pertitle GITHUB_TOKEN=$(gh auth token)).
- COMMITTED+PUSHED (2026-12-09): pertitle 1f22532 -> tsduck-expansion-eval (x265 roi-fix
  record, 4K range cells + drivers/reports, README table); ffmpeg-docker b0a5b44 -> main
  (x265 layer, build_static_x265qp.sh, release REPO/TAG overrides).
- v2 build #1 FAILED the static link gate: ffmpeg gained NEEDED libmvec.so.1 (x265 4.2
  -ffast-math vectorized math calls). Attempted libmvec.a static pin (build #2) FAILED
  configure's x265 probe link: libmvec.a ifunc resolvers reference loader-only
  _dl_x86_cpu_features (undefined when linked statically on glibc 2.39). FINAL FIX:
  disable -ffast-math in the x265 CMakeLists (scalar build, static link stays pure;
  patch in vendor tree + staged tree + roi-fix record #4). libmvec pins reverted.
  Rebuild #3 GREEN (all three static-link gates OK; NEEDED = glibc family + C++ + libcuda
  only, no libmvec). Smoke test: qp_probe offsets=2 + libx265 crf28 (aq-mode=1 default)
  exit 0, decode-clean; actuator live in the release binary (offsets 0->2 = 967694->770129
  B, -20.4%); X265_BUILD 217 (4.2) via x265_encoder_open_217 in the static lib.
  qp-static-v2 PUBLISHED: pertitle_encoding release, asset ffmpeg-qp-static-x86_64-linux-gnu.zip
  (133.9 MB, upload verified). release_static_qp.sh: 95M threshold + MODE_OVERRIDE (ffmpeg-docker).
