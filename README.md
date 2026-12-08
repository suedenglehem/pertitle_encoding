# pertitle — content-aware GOP optimizer (GOP-VMAF)

PRD: `prd/PRD_Content_Aware_GOP_Optimizer_VMAF.md`. Full state/decisions: `HANDOFF.md`.

One-line: 1-pass encoding where a learned per-GOP R-D/VMAF model (HistGradientBoosting on
per-GOP features) allocates per-GOP QP offsets through the `qp_probe` FFmpeg filter
(`vf_qp_probe.c` in the FFmpeg 9.1 tree → libx264 per-MB `quant_offsets`), closed-loop
calibrated against measured per-GOP bits. Beats x264 2-pass ABR (fixed params) on total VMAF
at matched bitrate, with a positive tail on held-out clips.

Layout:
- `tools/` — pipeline: `extract_features.py` → `train.py` (HGB) / `train_mlp.py` (torch) →
  `allocate.py` (Lagrangian per-GOP bits) → `run_phase2_loop.sh` (closed-loop encode/measure/update).
- `dataset/clipN.jsonl` — 256 rows/clip (crf 22..52 grid, per-GOP features + measured bits + VMAF).
- `models/*.joblib` — trained models (all8/all9 = in-sample; c1345678 = clip2 held-out).
- `phase1/` — work dirs (mp4/json artifacts; gitignored).

FFmpeg tree: `/dd2/andrei/ffmpeg-docker/ffmpeg-src` (run with `ffmpeg_g` + `LD_LIBRARY_PATH`
from `ffbuild/config.log`; build `make -j32`). GPU training on 2×3090 uses the `gpulock`
semaphore (`~/.claude/skills/gpulock`).

## Scores — in-regime (1080p, encode 2–8 Mbps)

Product regime (user spec): sources >720p at 2–30 Mbps, encodes >720p at 2–8 Mbps.
12-clip in-regime corpus (`dataset/hd*,sh*.jsonl`, crf 18–36), model `models/model_hd12.joblib`.
Baseline A = x264 2-pass ABR at target rate. Baseline B = plain 1-pass fixed-crf (no
optimization; crf chosen to land nearest to target). VMAF via libvmaf 3.2 vs source.

### Optimizer vs 2-pass ABR (sh4, held-out — unseen in training)

| Target | kbps (opt vs base) | mean | p05 | p01 | min |
|---|---|---|---|---|---|
| 2 Mbps | 2028 vs 2054 (−27) | +0.11 | +0.65 | +0.86 | +0.35 |
| 4 Mbps | 4028 vs 4039 (−11) | +0.16 | +0.76 | +0.69 | +0.99 |
| 8 Mbps | 7720 vs 8065 (−4.3%) | +0.03 | +0.26 | +0.60 | +1.24 |

All metrics win at equal-or-lower bitrate. Encode speed sh4@4M: 1-pass 9.8 s vs 2-pass 12.4 s.

### Optimizer vs fixed-crf 1-pass (sh4, matched rate)

Fixed-crf ladder: crf18=9271k, crf20=6277, crf22=3916, crf24=2549, crf26=1802 kbps.
Bitrate-slope-normalized: optimizer wins by ~+0.1 mean at 2M, ~+0.1 at 4M, ~+0.6–0.9 at 8M.
Key point: fixed crf has no rate control — at 8 Mbps it spends 9271 kbps for the same quality
the optimizer delivers at 7720 (−17%). The optimizer's value vs fixed crf is hitting the
requested rate, at the same 1-pass cost.

### Spread-content clips (sh9–sh11) @4 Mbps, in-domain (model_hd12)

| Clip | kbps (opt vs 2-pass) | mean | p05 | p01 | min |
|---|---|---|---|---|---|
| sh10 Dreamscape (1984) | 4164 vs 4030 (+134) | +0.08 | +0.06 | +0.13 | −0.76 |
| sh11 Aphrodite (1982) | 3984 vs 4026 (−42) | −0.06 | −0.48 | −0.99 | −1.13 |
| sh9 Dragnet (1987, grain) | 4091 vs 4048 (+43) | −0.09 | −1.36 | −2.27 | −2.58 |

Held-out under model_hd9 (clips unseen in training): sh10 mean +0.03, sh11 mean +0.14, sh9 mean
−0.50 / min −3.49 — the 12-clip corpus expansion closes the sh9 domain gap (loss narrows to
−0.09 mean / −2.58 min in-domain). sh9 = film-grain action: grain raises all GOPs' bits, so the
inter-GOP marginal-value spread (the allocation lever) is small and the model under-predicts
grain bits (loop plateaus at +43 kbps surplus; 0.5-crf grid ≈ 3% of bits at 4 Mbps).

### Multi-file matrix @4 Mbps (optimizer model_hd12 vs 2-pass ABR vs fixed-crf 1-pass)

Fixed-crf column: quality delta = fixed − optimizer (positive = fixed wins) at fixed's rate
relative to the optimizer's.

| Clip | kbps (opt vs 2-pass) | mean | p05 | min | fixed-crf nearest-4M | fixed − opt (mean / min) |
|---|---|---|---|---|---|---|
| sh4 (held-out) | 4028 vs 4039 (−11) | +0.16 | +0.76 | +0.99 | crf22=3916k (−2.8%) | +0.00 / +0.76 |
| sh3 (scene cuts) | 4133 vs 4024 (+109) | +0.25 | +2.48 | +2.61 | crf24=4062k (−1.7%) | −0.08 / +0.52 |
| hd2 (broadcast) | 4152 vs 4079 (+72) | +0.16 | +0.58 | +0.28 | crf24=3959k (−4.6%) | −0.19 / +0.58 |
| sh1 (clean) | 4024 vs 3986 (+38) | +0.01 | −0.03 | +0.35 | crf20=3019k (−25%) | −0.55 / −0.70 |
| sh2 (clean-low) | 3139 vs 4002 (−863) | −0.23 | −0.52 | −0.61 | crf20=2290k (−27%) | −0.42 / −0.80 |
| sh10 | 4164 vs 4030 (+134) | +0.08 | +0.06 | −0.76 | crf20=4299k (+3.2%) | +0.10 / +0.79 |
| sh11 | 3984 vs 4026 (−42) | −0.06 | −0.48 | −1.13 | crf26=2685k (−33%) | −1.04 / −1.04 |
| sh9 (grain) | 4091 vs 4048 (+43) | −0.09 | −1.36 | −2.58 | crf26=4486k (+9.7%) | +0.90 / +4.57 |

Readings: allocation headroom tracks inter-GOP marginal-value spread — scene-cut content (sh3)
wins big on tail vs 2-pass ABR (min +2.6), clean saturated clips (sh1, sh2) are near-ties,
film-grain (sh9) is the loss case. sh2 = grid-floor undershoot: clean low-complexity clip can't
spend 4 Mbps above the model's crf-18 training floor (lands 3139 kbps; 2-pass hits 4002).
Fixed crf has no rate control: its nearest-4M crf lands −43% to +29% off the requested rate,
while the optimizer lands within ±3.4% on 7 of 8 clips (sh2 the exception, at the grid floor).
Mean quality vs fixed-crf: optimizer wins 5/8 (ties sh4, fixed edges ahead on sh10/sh9 by
spending 3.2–9.7% MORE bits — rate-normalized ≈ parity). Product value: hit the requested rate
at 1-pass cost, quality at fixed-crf parity, tail strictly better on spread content.

Caveats:
- Grid quantization: 1 crf ≈ 6% bits at high rate; allocation grid uses 0.5 crf steps
  (`allocate.py --grid-step`). GLOBALCAL converges to a fixed-point (measured/predicted scale
  applied to the scaled curve re-selects the same crf); the per-GOP measured-bits loop breaks it.
- Mean objective trades tail (p05/min) for mean; `--p05-weight` protects tail.
- VMAF on clean 1080p content saturates (94–98): margins are small there; allocation's headroom
  grows with inter-GOP marginal-value spread (action/grain/scene-cut content).

## Scores — h265 (libx265), same in-regime 12-clip corpus

Actuator: `qp_probe` ROI side data → libx265 `quantOffsets` per-GOP (verified monotone).
Corpus `dataset265/*.jsonl` (12 clips, crf 18–36, 2080 rows), model `models/model_x265.joblib`
(CV mae: bits 0.2291 log-domain, vmaf 1.00, p05 1.39). Baseline = x265 2-pass ABR at target.
Loop matched 4 Mbps within 1% in 2 iterations.

### Optimizer vs x265 2-pass ABR @4 Mbps

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 (held-out) | 4011.0 vs 4038.9 (−0.7%) | +1.07 | +1.84 | +1.56 | +2.27 | 13/16 |
| sh3 (scene cuts) | 3979.4 vs 4024.2 (−1.1%) | +2.08 | +4.68 | +4.00 | +3.68 | 16/16 |

h265 wins are larger than h264 (x264 sh4 @4M: mean +0.16): x265's rate control spends more
uniformly across GOPs, so per-GOP allocation recovers more. Scene-cut content (sh3) shows the
pattern the optimizer targets — every GOP beats baseline at lower total rate.

## Scores — NVENC h265 (hevc_nvenc)

Actuator: `qp_probe` → `AV_FRAME_DATA_REGIONS_OF_INTEREST` → nvenc.c `pic_params.qpDeltaMap`
(CTU=32 grid, delta-QP mode). Working after 4 ffmpeg fixes (branch `qpmap-qp-probe`).
`hevc_nvenc` has no `-crf` knob — constqp via `-qp`, preset p4. Baseline = NVENC 1-pass VBR
at target (no 2-pass on NVENC). Corpus `dataset_nvenc/` (13 clips, `-qp` 18–36, 2080 rows) + model
`models/model_nvenc.joblib` (CV mae: bits 0.221 log-domain, vmaf 0.99, p05 1.61).

### Optimizer vs NVENC 1-pass VBR @4 Mbps

| Clip | kbps (opt vs base) | mean | p05 | p01 | min |
|---|---|---|---|---|---|
| sh4 | 4067.1 vs 4043.7 (+0.6%) | +0.06 | +0.14 | +0.12 | +0.32 |
| sh3 | 4233.0 vs 4277.0 (−1.0%) | +0.07 | +0.10 | +1.49 | +1.38 |

All quality metrics positive on both clips; sh3 wins at lower rate. Smaller margins than x265:
NVENC's VBR baseline locks rate well on saturated content (VMAF 94–97 → thin redistribution
headroom); the tail (p01 +1.49 on sh3) is the allocation's signature.

## Scores — AV1 (libsvtav1, CPU)

Actuator: `qp_probe` ROI side data → SVT-AV1 `ROI_MAP_EVENT` segment QP delta via a new
`roi_side` option in libsvtav1.c (full-frame segment on the 64×64-superblock ROI map,
per-picture via `EbPrivDataNode`). Requires CRF/CQP rc (VBR rejected). Two ABI gotchas:
libsvtav1's private `preset` is the numeric enc_mode (8 = medium; `-preset medium` fails),
and SVT-AV1 4.x loads the `p_app_private` node pointer through a 32-bit zero-extended
stack slot — plain-heap pointers (>4 GiB) are truncated and dereferenced (SIGSEGV); fixed
with one `mmap(MAP_32BIT)` page per ROI event (tree commit 4871f0342b). Corpus
`dataset_av1/` (13 clips, crf 18–36, preset 8, 2080 rows) + model `models/model_av1.joblib`
(CV mae: bits 0.276 log-domain, vmaf 0.54, p05 0.75). Baseline = libsvtav1 2-pass ABR at target.

### Optimizer vs AV1 2-pass ABR @4 Mbps

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 (held-out) | 3932.7 vs 4123.3 (−4.6%) | +0.27 | +0.51 | +0.38 | +3.29 | 10/16 |
| sh3 (scene cuts) | 4013.0 vs 4357.2 (−7.9%) | +0.69 | +1.55 | +1.66 | +3.49 | 16/16 |

Both clips win on rate *and* every quality metric; sh3 (scene cuts) again sweeps all 16 GOPs —
the allocation's signature pattern. AV1's actuator slope is flat: full-frame segment offsets
move bits ~1.1% per crf unit (x264 ~6%), because SVT's CRF+AQ absorbs uniform segment
offsets. The loop therefore converges at ~50 kbps/iter with a reachable band of ±9–13%
around the base, so BASE_CRF must be matched to the target rate (measured: sh4 crf20 =
3814 kbps, sh3 crf25 = 4191 kbps). SVT's 2-pass ABR overshoots target by 3–9%, which the
1-pass optimizer recovers.

### One-pass learned allocation — single command, no measurement loop

`tools/optimize.sh SRC.mp4 --codec libsvtav1 --target-kbps 4000 --model models/model_av1.joblib`
runs features → Lagrangian allocation → one encode, and writes a JSON report of the controls
applied plus per-GOP predicted vs measured bits. The allocation emits offsets in *actuator
units* (`--actuator-kappa`: SVT segment-QP offsets move bits ~7× flatter than crf, and the
adapters quantize them to integer QP deltas, so offsets are integer actuator steps).

| Clip | kbps (1-pass vs 2-pass base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 | 3762.5 vs 4123.3 (−8.7%) | +0.23 | +0.48 | +0.37 | +3.70 | 13/16 |
| sh3 | 3493.5 vs 4357.2 (−19.9%) | +0.42 | +1.27 | +1.41 | +3.47 | 14/16 |

No measurement, no iterations: every quality metric beats the 2-pass baseline at 9–20% lower
rate. The landing rate is bounded by the model's total-bits bias (−6%…−13% vs target here);
when the rate must hit target within 1%, run the closed-loop `run_phase2_loop.sh` — the
one-pass allocation is its initial condition.

## CBR/VBV mode (x264) — encoder locks level, learned allocation shapes

`optimize.sh SRC --codec libx264 --target-kbps 4000 --maxrate-kbps 4480 --bufsize-kbits 8960`
(one command) and the closed loop `run_phase2_loop.sh` with `MAXRATE=4480 BUFSIZE=8960`.

Architecture: under VBV the encoder's own rate control must own the *level* — a
CRF-trained model can't predict VBV-clamped bits, and the per-GOP measured-bits
loop fights the shared buffer (measured: plateaus at ~3050 kbps @4M/1s-buffer;
per-GOP measured targets are non-stationary under VBV coupling; crf-level
calibration plateaus at ~3400). So: ABR (`-b:v`) locks the average,
maxrate/bufsize bound the peak, and the learned allocation enters as **zero-mean
per-GOP offsets** (shape, not level). `vbv.py` simulates the leaky bucket at GOP
boundaries and shapes the offsets so the buffer never over/underflows.

Measured encoder constraint (x264 1-pass, sh4): the average pins at **81% of
maxrate with a 1s buffer, 89% @2s, 94% @4s**, and b:v saturates while VBV is
tight (b:v 8000k with maxrate 4000k/bufsize 4000k → 3270 kbps, same as b:v
4000k). Landing the average on target therefore needs peak headroom:
maxrate = 1.12×target. The loop calibrates b:v to land measured on target in 2–3
iterations.

### CBR loop vs 2-pass ABR+VBV @4 Mbps (maxrate 4480k, bufsize 8960k)

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins | peak (opt vs base) |
|---|---|---|---|---|---|---|---|
| sh4 | 3986.9 vs 3902.2 | +0.11 | +0.16 | +0.59 | +1.10 | 10/16 | 41.0 vs 52.1 Mbps |
| sh3 | 3995.4 vs 3903.4 | +0.55 | +1.06 | +0.89 | +1.96 | 13/16 | 34.7 vs 41.4 Mbps |

Both land within 0.3% of the 4000 kbps target, every quality metric wins, and the
frame-rate peak is 16–21% *lower* than the 2-pass baseline (the VBV-shaped
allocation spends smoother). Baseline = 2-pass ABR with the same maxrate/bufsize.

### One-pass CBR (no loop)

sh4 3223.2 kbps, sh3 3290.1 — VBV-clean (0 residual violations in the simulated
buffer trajectory, 0 encoder VBV warnings), landing at ~81% of target: the
conservative side of the x264 1-pass VBV pin. When the average must hit target,
run the loop (b:v calibration, 2–3 iterations).

## Fallback & strict mode (PRD 13.2/19, acceptance 8/11)

`optimize.sh` deterministic fallback when the model is missing/invalid
(`--fallback`): `heuristic` (default — uniform allocation, actuator stays wired,
report says `fallback: heuristic`) | `encoder_default` (plain encode, no control)
| `error` (exit 3, clear message). `--device cpu` rejects GPU-only encoders
(exit 2) — CPU encoders and CPU-only sklearn inference run as-is. `--strict`
forbids fallback AND verifies the control reached the encoder: a PROBE encode
(alternating ±AMP actuator offsets; AMP=3 for 1:1 actuators, AMP=4 for the flat
AV1 one) against a zero-offset baseline with the same `-vf` wiring; strict mode
requires per-GOP `log(bits_base/bits_probe)` vs the pattern correlation > 0.4,
else exit 4 — strict fails rather than pretending (acceptance 8). The probe
pattern is needed because the product's own offsets are often small: AV1's
actuator moves bits 1.1%/unit against 1–3% SVT cross-GOP coupling noise
(product-vs-baseline corr 0.29–0.35, inseparable); the probe is measurable on
every codec with a working adapter.

Test matrix (sh4/sh3 @4 Mbps):

| Test | Result |
|---|---|
| model missing, `fallback=error` | exit 3, clear message |
| model missing, `fallback=heuristic` | encodes uniform, report `fallback: heuristic` |
| model missing, `fallback=encoder_default` | plain encode, report `fallback: encoder_default` |
| `--strict` + model missing | exit 3 (strict forbids fallback) |
| `--strict` + libx264 | exit 0, `controls_applied: yes` |
| `--strict` + libx265 | exit 0, `controls_applied: yes` |
| `--strict` + libsvtav1 (sh4/sh3) | exit 0, `controls_applied: yes` — probe ±4 clears the 1–3% coupling noise the product's ±1 offsets can't |
| `--strict` + libvpx-vp9 (no adapter) | exit 4 — fails, doesn't pretend |
| `--device cpu` + hevc_nvenc | exit 2, clear rejection |
| `--device cpu` + libx264 | encodes on CPU |

Actuator findings from building the verifier: (1) the zero-offset ROI baseline is
byte-identical to a no-filter encode (AV1: 14303188 B both) — the ROI path is a
no-op at zero offsets, so the baseline isolates the probe pattern cleanly;
(2) with a flat actuator (κ>1) a 0.5-crf allocation grid divides into sub-unit
offsets that `lrint()` collapses to zero (AV1 one-pass offsets → `[1,0,…,0]`),
so the allocation grid step scales with κ (`--grid-step = 0.5·κ`); (3) ffprobe's
`frame=qp` is empty for h264 (QP export is a decoder private option), so control
is certified on the bitstream, not the decoded QP.

## Scene-cut-aware GOP boundaries (PRD 8.3, acceptance 2)

`optimize.sh --scene-cut on|off|auto` (default `off` = fixed grid, bit-exact with
prior behavior). Pipeline: `tools/scene.py` runs ffmpeg `scdet`, logs every cut
with confidence, classifies hard cuts (score ≥ 12) vs gradual transitions, and
builds GOP bounds — split at hard cuts (no GOP crosses one), anti-strobe merge
of segments < `gop_min` by lowest cut score (flashes don't shatter structure),
grid cap at `gop_max`. Bounds flow to the extractor (per-segment features with
`len`), the allocator (bits = per-frame rate × segment length), and the encoder:
`qp_probe cuts=` (segment-indexed offsets) + `-force_key_frames` at every bound.
Verified on sh4: 6 cuts (5 hard, conf .79–.87), 12 GOPs vs 16 grid, flash cut at
f=11 merged away, forced I-frames at all 13 bounds, `--strict` probe certifies
the segment-indexed control (`controls_applied: yes`).

Indexing gotcha that made this honest: `cuts` must carry ALL segment-start
frames including 0 — the extractor bisects `bounds` (incl. 0) while the filter
counts boundaries passed, so dropping the 0 shifted every offset one segment
late (pulse test: +4 on segment 3 diverged packet 212, exactly segment 4).

Quality note (measured, one-pass x264, same base crf, honest result on this
corpus): sh4 scene 5621 kbps vs fixed 5456, mean VMAF 96.85 vs 96.98
(ratio 1.17 content: alignment gains ≈ 0, 13 forced keyframes cost bits);
sh3 scene 5250.7 vs 5006.4, mean 93.16 vs 93.38. Cut-aligned frames
(±6f around each bound) improved on 7/12 (sh4) and 10/13 (sh3) windows
(best +1.32, +0.91) — the local effect is real, the net is dominated by
keyframe cost on few-cut, moderate-heterogeneity clips. Scene mode pays
where cuts coincide with large complexity jumps (corpus candidates:
clip2 ratio 5.0, real5 66); on uniform content keep `--scene-cut off`.

## Media correctness (PRD 20, acceptance 10)

`tools/verify_media.py SRC OUT [--enc-log L] [--json J]` — gates every
`optimize.sh` run (strict mode: any violation → exit 5): full decode pass
(decoder compatibility), frame count preserved, PTS strictly monotone, no
new drop gaps, duration match ≤1.5 frames, width/height/pix_fmt unchanged.
Gap threshold is source-relative: a source-inherent discontinuity (VFR,
MPEG-TS pts gap) passes through untouched; only gaps the encoder *introduces*
fail. Encoder-log scan for dropped/duplicate/non-monoton markers feeds the
report (`report.media`).

Sweep (`tools/media_sweep.sh`, all through the strict gate on 6s synthetics):
progressive 25p/29.97/59.94 (360f exact at 6.006s), 10-bit (yuv420p10le
preserved — no silent downgrade), 4:2:2, burned-in graphics box, fade-in/out
+ 1-frame white flash, 50i interlaced (fps=50,interlace), VFR setpts warp
(warn-only as designed), MPEG-TS with a genuine 8s pts discontinuity
(preserved, not flagged, not "fixed"), and committed phase1 artifacts across
x264-CBR / optimizer-loop / NVENC / SVT-AV1 (750f, gap 0.04s, decode clean).
A/V: product path is video-only by design; recommended `-map 0:v -map 1:a
-c:a copy` mux lands start diff 0.000s, duration diff 0.000s vs source.

Negative controls prove the gate bites: 60%-truncated file → FAIL exit 1
(no traceback), half-res rescale → FAIL width/height violation.

Limitations (documented, not papered over): HDR color-metadata pass-through
is encoder-level and unchecked here; field-order flags survive the container
but are not verified bit-exactly; the sweep covers ≤30s clips — "long
streams" acceptance leans on the 750f phase1 artifacts, not multi-hour runs.

## Mux-side CBR (backlog #3): what ffmpeg's mpegts muxer actually does

`optimize.sh --muxrate K` muxes the output into a strict-bitrate MPEG-TS
(null padding at K kbps), then `tools/ts_arrival.py` audits it by parsing the
188-byte packets: null padding structure, elementary-stream byte-rate per 1s
window (nulls excluded), and **decoder-buffer occupancy** — bytes arriving at
muxrate pacing vs consumption at PTS. Findings, all measured (x264 sh4, 30s):

- The muxer is a writer, not a pacer: `muxrate` guarantees the *average*
  (padding is inserted to reach it) but nothing about local arrival. With
  big margins the padding clumps — a 12% margin on a VBV encode produced a
  **6.7-second stretch with zero null packets**; a 2.6% margin on open ABR
  still left 2.2s null deserts.
- Buffer oscillation tracks the ENCODER, not the muxer: vbv-bufsize 2M→8M
  doubles the swing (279→521 kB); muxrate choice barely moves it.
- Tight margin + VBV-shaped encoder is the good regime: bufsize 2M @ muxrate
  target+2.5% → null gaps p95 = 1 packet, oscillation ≈ 280 kB; the full
  product path (`--maxrate-kbps 4000 --bufsize-kbits 2000 --muxrate 4100`)
  lands at 301 kB.
- Oversubscription is detected, not shipped silently: if the encode measures
  ≥ the requested muxrate, the container cannot be constant-rate — the report
  flags `mux.oversubscribed` and prints the minimum honest muxrate.

Rules for broadcast use: run the CBR/VBV path (`--maxrate-kbps`), not open
ABR; set `--muxrate` to measured+1..2% (remux if the guard fires — the guard
prints the right value); size the decoder buffer for encoder bufsize + ~1MB.
What ffmpeg fundamentally can't do here: close the loop — the encoder paces
against its own VBV model and never sees mux arrival. True content-aware CBR
would need mux-paced feedback into rate control (or a scheduler that co-designs
encoder VBV and null pacing), which is why this stays a bounded-margin product,
not a broadcast multiplexer. That surgery is explicitly parked — user decision
2026-12-08: a separate project, much later.
