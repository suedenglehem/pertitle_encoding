# pertitle — content-aware GOP optimizer (GOP-VMAF)

PRD: `prd/PRD_Content_Aware_GOP_Optimizer_VMAF.md`. Full state/decisions: `HANDOFF.md`.

One-line: 1-pass encoding where a learned per-GOP R-D/VMAF model (HistGradientBoosting on
per-GOP content features) allocates per-GOP QP offsets through the `qp_probe` FFmpeg filter,
so each ~2 s GOP gets the rate it *needs* while the title lands on the requested average.
Beats 2-pass ABR (fixed params) on VMAF at matched-or-lower bitrate on spread content, in a
single pass, for four codecs (x264, x265, NVENC h265, SVT-AV1).

**Product regime:** sources >720p at 2–30 Mbps → encodes >720p at 2–8 Mbps. All scores below
are measured in this regime with libvmaf 3.2 vs source. Outside it the models are untrained —
the fallback keeps you encoding, not the accuracy claim (see *Scope & limits*).

---

## How it works

```
SRC.mp4 ──► extract_features.py ──► model (models/*.joblib) ──► allocate.py ──► ffmpeg one pass
            per-GOP content feats    bits + VMAF per GOP         per-GOP QP       -vf qp_probe=…
            (ydif, sat, dc, len…)    per (GOP, crf) pair         offsets          offsets per GOP
                                                     ▲                                        │
                                                     └──── optional closed loop ◄── measured per-GOP bits
                                                          (run_phase2_loop.sh)
```

The actuator is the `qp_probe` filter (our FFmpeg 9.1 tree, branch `qpmap-qp-probe`,
`vf_qp_probe.c`): per-GOP CRF/QP *offsets* around a base operating point, delivered as
x264/x265 per-MB `quantOffsets`, NVENC `qpDeltaMap` (CTU-32 grid), or SVT-AV1 ROI-map
segment-QP deltas. The offset allocation is rate-neutral around the base — the optimizer
*shapes* the rate across GOPs; the base point sets the *level*.

## Install / run

Entry point is **`tools/optimize.sh`** — one command, one encode, one JSON report. It fires
our custom ffmpeg itself (`nice -n 10`, tree at `/dd2/andrei/ffmpeg-docker/ffmpeg-src` with
`LD_LIBRARY_PATH` set inside the script). The `qp_probe` filter exists **only** in that tree;
system ffmpeg fails with `No such filter: qp_probe`.

```bash
cd /dd2/andrei/pertitle
tools/optimize.sh IN.mp4 --codec libx264 --target-kbps 4000 --model models/model_hd12.joblib
```

**Codecs & model files (pick the matching pair):**

| `--codec` | `--model` | actuator | corpus (train) | notes |
|---|---|---|---|---|
| `libx264` | `models/model_hd12.joblib` | x264 `quantOffsets` (~6 % bits / crf-unit) | 12 clips, crf 18–36 | 2-pass-ABR baseline supported |
| `libx265` | `models/model_x265.joblib` | x265 `quantOffsets` (verified monotone) | `dataset265/`, 12 clips, crf 18–36, 2080 rows | biggest wins (x265 RC is uniform) |
| `hevc_nvenc` | `models/model_nvenc.joblib` | `qpDeltaMap` CTU-32, delta-QP | `dataset_nvenc/`, 13 clips, `-qp` 18–36, 2080 rows | constqp `-qp` (no `-crf`), preset p4, GPU |
| `libsvtav1` | `models/model_av1.joblib` | ROI-map segment QP (`-roi_side 1`) | `dataset_av1/`, 13 clips, crf 18–36, 2080 rows | CPU only here (GPUs lack AV1); numeric `-preset 8` |

**All flags** (defaults in parentheses):

```
--codec C (libsvtav1)      --target-kbps N (4000)     --model FILE (model_av1.joblib)
--gop N (48)               --base-crf auto|N (auto)   --objective mean|log (mean)
--p05-weight W (0.0)       --kappa auto|F (auto)      --preset auto|NAME (auto)
--out OUT.mp4 (near SRC)   --report R.json            --grid-floor N (auto)
--maxrate-kbps K ("")      --bufsize-kbits K ("")     --muxrate K ("")       ← CBR cases below
--scene-cut on|off|auto    --fallback heuristic|encoder_default|error (heuristic)
--device auto|cpu          --strict                   (exit codes: 2 usage/device,
                          3 fallback=error, 4 strict control-verification fail, 5 media gate)
```

The report (`--report`) records `measured_kbps`, per-GOP predicted vs measured bits,
`controls_applied`, `fallback`, `scene_cut`, `media`, `mux`.

---

## The three rate-control cases

Pick one row; everything else stays default.

| Case | Flags | What you get | Use when |
|---|---|---|---|
| **1. VBR** | *(nothing extra)* | true VBR: per-GOP quality, **average ≈ target**, peaks unbounded | VOD/HTTP, everything that buffers ahead |
| **2. Constrained VBR** | `--maxrate-kbps K --bufsize-kbits B` | average on target, peak capped, buffer-safe (VBV) | low-latency, adaptive ladders with profile caps |
| **3. Strict CBR** | case 2 **+** `--muxrate K` | constant *total* MPEG-TS rate (ES + null padding), audited | broadcast / TS delivery |

### Case 1 — VBR (default mode)

```bash
tools/optimize.sh IN.mp4 --codec libx264    --target-kbps 4000 --model models/model_hd12.joblib
tools/optimize.sh IN.mp4 --codec libx265    --target-kbps 4000 --model models/model_x265.joblib
tools/optimize.sh IN.mp4 --codec libsvtav1  --target-kbps 4000 --model models/model_av1.joblib
tools/optimize.sh IN.mp4 --codec hevc_nvenc --target-kbps 4000 --model models/model_nvenc.joblib
```

What runs: the model auto-matches a base CRF whose *predicted* average equals your target
("base crf auto-match"), then the Lagrangian allocation emits per-GOP offsets that maximize
the objective at that level; ffmpeg runs `-crf <base>` + `qp_probe` offsets in one pass.
Guarantee: average lands on target within model bias (±3.4 % on 7/8 corpus clips;
closed loop below drives it under 1 %). No peak bound — use case 2 if something downstream
has a buffer.

### Case 2 — Constrained VBR (VBV): the encoder owns the level, the model owns the shape

```bash
tools/optimize.sh IN.mp4 --codec libx264 --target-kbps 4000 \
    --maxrate-kbps 4480 --bufsize-kbits 8960
```

Architecture (measured, then designed against): a CRF-trained model cannot predict
VBV-clamped bits, and a per-GOP measured-bits loop fights the shared buffer (plateaus
~3050 kbps @4M/1 s). So under `--maxrate-kbps` the wrapper switches level control to the
encoder (`-b:v` ABR + maxrate/bufsize clamp the peak) and the learned allocation enters as
**zero-mean per-GOP offsets** — shape, not level. `vbv.py` simulates the leaky bucket at GOP
boundaries and shapes offsets so the buffer never over/underflows.

Measured encoder physics (x264 1-pass, sh4): the average pins at **81 % of maxrate with a 1 s
buffer, 89 % @2 s, 94 % @4 s**; `-b:v` saturates while VBV is tight (b:v 8000k @ maxrate
4000k/bufsize 4000k → 3270 kbps = same as b:v 4000k). Landing the average on target therefore
needs peak headroom: **maxrate ≈ 1.12×target**. `--strict` verifies the encoder actually
locked the requested level.

Closed loop (`MAXRATE=4480 BUFSIZE=8960 tools/run_phase2_loop.sh …`, 2–3 iterations, b:v
calibrated to land on target) vs 2-pass ABR with the same VBV:

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins | peak (opt vs base) |
|---|---|---|---|---|---|---|---|
| sh4 | 3986.9 vs 3902.2 | +0.11 | +0.16 | +0.59 | +1.10 | 10/16 | **41.0 vs 52.1 Mbps** |
| sh3 | 3995.4 vs 3903.4 | +0.55 | +1.06 | +0.89 | +1.96 | 13/16 | **34.7 vs 41.4 Mbps** |

Both within 0.3 % of the 4000 kbps target, every quality metric wins, and the frame-rate peak
is 16–21 % *lower* than baseline — the VBV-shaped allocation spends smoother, which is exactly
what case 3 needs. One-pass CBR (no loop) is VBV-clean but lands ~81 % of target (x264 pin —
sh4 3223 kbps, sh3 3290 kbps); run the loop when the average must hit. Validated on x264; the
VBV physics numbers above are x264-specific.

### Case 3 — Strict CBR container (MPEG-TS `muxrate`)

```bash
tools/optimize.sh IN.mp4 --codec libx264 --target-kbps 4000 \
    --maxrate-kbps 4000 --bufsize-kbits 2000 --muxrate 4100
```

`--muxrate K` remuxes the verified output into a strict-bitrate MPEG-TS (null padding at K
kbps) and `tools/ts_arrival.py` audits the container by parsing every 188-byte packet: null
structure, ES byte-rate per 1 s window (nulls excluded), and **decoder-buffer occupancy**
(muxrate-paced arrival vs PTS-paced consumption).

What ffmpeg's muxer really does (all measured, x264 sh4 30 s) — read before trusting
`muxrate` as a pacer:

- **The muxer is a writer, not a pacer.** `muxrate` guarantees the *average* only; padding is
  inserted to reach it, with no claim about local arrival. A 12 % margin on a VBV encode
  produced a **6.7 s stretch with zero null packets**; even 2.6 % on open ABR left 2.2 s
  null deserts.
- **Buffer oscillation tracks the ENCODER, not the muxer:** vbv-bufsize 2M→8M doubles the
  swing (279→521 kB); the muxrate choice barely moves it.
- **Good regime = VBV-shaped encoder + tight margin:** bufsize 2M @ muxrate target+2.5 % →
  null gaps p95 = 1 packet, oscillation ≈ 280 kB; the product path
  (`--maxrate-kbps 4000 --bufsize-kbits 2000 --muxrate 4100`) lands at **301 kB**.
- **Oversubscription is caught, not shipped silently:** if the encode measures ≥ the requested
  muxrate the container cannot be constant-rate (measured: 0 nulls, 5 MB swing); the report
  flags `mux.oversubscribed` and prints the minimum honest muxrate.

**Broadcast rules:** always run the VBV path (case 2), never open ABR; set `--muxrate` to
measured+1…2 % (remux if the guard fires — it prints the right value); size the decoder
buffer for encoder `bufsize` + ~1 MB. Standalone audit:
`tools/ts_arrival.py FILE.ts --muxrate 4100000 [--json out.json]`.

What ffmpeg fundamentally *cannot* do here: close the loop — the encoder paces against its
own VBV model and never sees mux arrival. True content-aware CBR would need mux-paced
feedback into rate control. That surgery is explicitly parked — **user decision 2026-12-08:
a separate project, much later.** pertitle's stance is final: bounded-margin `--muxrate`,
audited.

---

## Scores — in-regime (1080p, encode 2–8 Mbps)

### x264 — vs 2-pass ABR (sh4, held-out; model_hd12)

| Target | kbps (opt vs base) | mean | p05 | p01 | min |
|---|---|---|---|---|---|
| 2 Mbps | 2028 vs 2054 (−27) | +0.11 | +0.65 | +0.86 | +0.35 |
| 4 Mbps | 4028 vs 4039 (−11) | +0.16 | +0.76 | +0.69 | +0.99 |
| 8 Mbps | 7720 vs 8065 (−4.3%) | +0.03 | +0.26 | +0.60 | +1.24 |

All metrics win at equal-or-lower bitrate. Speed sh4@4M: 1-pass 9.8 s vs 2-pass 12.4 s.

### x264 — multi-file matrix @4 Mbps (vs 2-pass ABR vs fixed-crf 1-pass)

Fixed-crf delta = fixed − optimizer (positive = fixed wins) at fixed's rate vs ours.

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

Readings: allocation headroom tracks **inter-GOP marginal-value spread** — scene-cut content
(sh3) wins big on tail (min +2.6), clean saturated clips are near-ties, film-grain (sh9) is
the loss case (grain raises every GOP's bits → little to move; model under-predicts grain).
sh2 = grid-floor undershoot: a clean clip can't spend 4 Mbps above the model's crf-18
training floor (`--grid-floor`). Fixed crf has no rate control: its nearest-4M point lands
−43 %…+29 % off requested rate; the optimizer lands ±3.4 % on 7/8. Mean vs fixed-crf: 5/8
wins (the 2 "losses" have fixed spending 3–10 % MORE bits — rate-normalized ≈ parity).

### x265 — vs 2-pass ABR @4 Mbps (model_x265)

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 (held-out) | 4011.0 vs 4038.9 (−0.7%) | +1.07 | +1.84 | +1.56 | +2.27 | 13/16 |
| sh3 (scene cuts) | 3979.4 vs 4024.2 (−1.1%) | +2.08 | +4.68 | +4.00 | +3.68 | **16/16** |

x265 wins are larger than x264: x265's RC spends more uniformly across GOPs, so per-GOP
reallocation recovers more. sh3 = the target pattern: every GOP beats baseline at lower rate.

### NVENC h265 — vs NVENC 1-pass VBR @4 Mbps (model_nvenc; no 2-pass on NVENC)

| Clip | kbps (opt vs base) | mean | p05 | p01 | min |
|---|---|---|---|---|---|
| sh4 | 4067.1 vs 4043.7 (+0.6%) | +0.06 | +0.14 | +0.12 | +0.32 |
| sh3 | 4233.0 vs 4277.0 (−1.0%) | +0.07 | +0.10 | **+1.49** | +1.38 |

All metrics positive on both clips. Margins smaller than x265: NVENC's VBR baseline locks
rate well on saturated content (VMAF 94–97 → thin redistribution headroom); the tail is the
allocation's signature.

### SVT-AV1 (CPU) — vs 2-pass ABR @4 Mbps (model_av1)

Closed loop (per-GOP measured-bits calibration):

| Clip | kbps (opt vs base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 (held-out) | 3932.7 vs 4123.3 (−4.6%) | +0.27 | +0.51 | +0.38 | +3.29 | 10/16 |
| sh3 (scene cuts) | 4013.0 vs 4357.2 (−7.9%) | +0.69 | +1.55 | +1.66 | +3.49 | **16/16** |

One-pass learned allocation (single `optimize.sh`, no measurement, no iterations):

| Clip | kbps (1-pass vs 2-pass base) | mean | p05 | p01 | min | GOP wins |
|---|---|---|---|---|---|---|
| sh4 | 3762.5 vs 4123.3 (**−8.7%**) | +0.23 | +0.48 | +0.37 | +3.70 | 13/16 |
| sh3 | 3493.5 vs 4357.2 (**−19.9%**) | +0.42 | +1.27 | +1.41 | +3.47 | 14/16 |

AV1's actuator is **flat**: segment offsets move bits ~1.1 %/crf-unit (x264 ~6 %; SVT's
CRF+AQ absorbs them), so loop reach is ±9–13 % around base and `--base-crf` must match the
target (measured: sh4 crf20 = 3814k, sh3 crf25 = 4191k). One-pass landing is bounded by the
model's total-bits bias (−6…−13 % here); run the loop when rate must hit within 1 %. SVT's
own 2-pass ABR overshoots target by 3–9 % — the optimizer recovers exactly that.

### Caveats that apply everywhere

- Grid quantization: 1 crf ≈ 6 % bits at high rate; allocation grid uses 0.5-crf steps
  scaled by actuator flatness (`--grid-floor`, `--kappa`, `--grid-step = 0.5·κ` in allocate).
- `--objective mean` trades tail for mean; `--p05-weight W` protects the tail.
- VMAF saturates on clean 1080p (94–98): margins are small there by construction; the
  optimizer's value grows with content heterogeneity.

---

## Operating modes & guarantees

### Single pass vs closed loop

- `optimize.sh` — **single pass, no measurement**: model IS the controller. Writes what was
  applied + per-GOP predicted-vs-measured bits into the report. This is the product path.
- `tools/run_phase2_loop.sh` — closed loop: encode → measure per-GOP bits → update base &
  offsets → re-encode, converging in 2–3 iterations (VBR ±1 % rate; CBR b:v calibration).
  Use when rate must hit exactly; the one-pass allocation is its initial condition.

### Scene-cut-aware GOPs — `--scene-cut on|off|auto` (default off = fixed grid, bit-exact)

`tools/scene.py` runs ffmpeg `scdet`, classifies hard cuts (score ≥ 12) vs gradual, builds GOP
bounds (no GOP crosses a hard cut; anti-strobe merge of segments < `gop_min` so flashes don't
shatter structure; `gop_max` grid cap). Bounds flow to extractor (per-segment `len`),
allocator (bits = per-frame rate × segment length), encoder (`qp_probe cuts=` +
`-force_key_frames`). `--strict` certifies the segment-indexed control.

Honest quality result (one-pass x264, same base crf): sh4 5621 vs 5456 kbps, mean 96.85 vs
96.98; sh3 5250.7 vs 5006.4, mean 93.16 vs 93.38 — cut-aligned frames improved 7/12 (sh4)
and 10/13 (sh3) windows, net dominated by keyframe cost. **Pays where cuts coincide with
large complexity jumps** (corpus: clip2 ratio 5.0, real5 66); on uniform content keep it off.

### Fallback & strict — PRD 13.2/19, acceptance 8/11

Model missing/invalid: `--fallback heuristic` (default: uniform allocation, actuator stays
wired) | `encoder_default` (plain encode) | `error` (exit 3). `--device cpu` rejects
GPU-only encoders (exit 2), never silently. `--strict` forbids fallback AND certifies
control reached the encoder: a PROBE encode (alternating ±κ-scaled offsets) vs zero-offset
baseline, requiring per-GOP log-bit correlation > 0.4 — else exit 4. **Strict fails rather
than pretending**: `libvpx-vp9` (no adapter) exits 4 while x264/x265/SVT-AV1/NVENC certify.

| Test | Result |
|---|---|
| model missing, `fallback=error` / `heuristic` / `encoder_default` | exit 3 / uniform encode + report tag / plain encode |
| `--strict` + model missing | exit 3 (strict forbids fallback) |
| `--strict` + libx264 / libx265 / libsvtav1 | exit 0, `controls_applied: yes` |
| `--strict` + libvpx-vp9 (no adapter) | exit 4 — fails, doesn't pretend |
| `--device cpu` + hevc_nvenc | exit 2, clear rejection |

### Media correctness gate — PRD 20, acceptance 10

`tools/verify_media.py SRC OUT [--enc-log L] [--json J]` gates every `optimize.sh` run
(strict mode: any violation → exit 5): full decode pass (decoder compatibility), frame count
preserved, PTS strictly monotone, **source-relative** drop-gap check (a source-inherent
discontinuity — VFR, TS pts gap — passes through; only encoder-*introduced* gaps fail),
duration ≤ 1.5 frames, width/height/pix_fmt hard (`r_frame_rate` mismatch = warning).
Encoder-log scan for drop/duplicate markers feeds `report.media`.

Sweep (`tools/media_sweep.sh`, strict gate, 6 s synthetics): 25p/29.97/59.94 progressive,
10-bit (no silent downgrade), 4:2:2, burned graphics, fade + 1-frame white flash, 50i
interlaced, VFR (warn-only), MPEG-TS with genuine 8 s pts discontinuity (preserved, not
"fixed"); committed phase1 artifacts across all four codecs clean (750f). A/V: product path
is video-only by design; `--out` + `-map 0:v -map 1:a -c:a copy` mux lands 0.000 s/0.000 s.
Negative controls prove the gate bites: 60 %-truncated → FAIL exit 1 (clean), half-res →
geometry violation.

---

## Gotchas (all earned)

- **Escaping:** `qp_probe` `offsets=1.5\,-2.0\,...` — raw commas break the filtergraph.
- **Custom tree only:** system ffmpeg has no `qp_probe`; after any ffmpeg-tree rebuild run
  `sudo make install -j 32` (`ffmpeg_g` resolves libs via DT_RPATH `/usr/local`).
- **ffmpeg eats stdin:** inside `while read` loops ffmpeg swallows the redirected input file —
  `-nostdin` (or `</dev/null`) is mandatory in any scripted multi-segment pipeline.
- **AV1:** libsvtav1's private preset is the *numeric* enc_mode (`-preset 8`, not `medium`);
  the actuator needs `-roi_side 1`; VBR rc is rejected (CRF/CQP only) — AV1 CBR-mode is
  untested here; SVT 4.x `p_app_private` 32-bit truncation fixed via `mmap(MAP_32BIT)`
  (tree commit 4871f0342b).
- **NVENC:** no `-crf` — constqp `-qp`, preset p4; qpDeltaMap needs CTU=32 grid + 4-byte-aligned
  size (four-tree-bug saga in HANDOFF).
- **B-frames:** PTS in file order is *decode* order — sort by PTS before any search (bit our
  own TS analyzer).
- `ffprobe -select_streams` repeated flags **override** (probe all, filter in code);
  `frame=qp` is empty for h264 (control is certified on the bitstream, not decoded QP);
  filter_complex outputs can't take `-c copy`; ffprobe has no `setfields` filter (use
  `fps=50,interlace=scan=tff`).

## Scope & limits (documented, not papered over)

- Trained regime: >720p sources 2–30 Mbps → 2–8 Mbps encodes, 1080p corpus, GOP 48 @25p.
  Other resolutions/rates (incl. **4K ≥2048p 10–100 Mbps → 720p 1–3 Mbps — next planned
  work**) need a fresh corpus + retrain; `--fallback heuristic` keeps you functional meanwhile.
- HDR color-metadata pass-through is encoder-level, unchecked; field flags survive but aren't
  bit-verified; long-stream acceptance = 750f artifacts, not multi-hour runs.
- CBR/VBV physics numbers are x264-validated; mux-side CBR is bounded-margin by design
  (encoder↔mux feedback loop = **parked separate project**, user decision 2026-12-08).
- Segment-level preset switching (per-scene multi-encode+concat): measured **negative**
  (−1.0 VMAF mean, −8.3 min, 3.1× slower on the clean control) — keyframe/ABR overhead
  dominates; not part of the product.
- Backlog (open, needs user go): VCA-based content-aware CBR schedules, A/V drift on
  long encodes (mux-side; work stopped by user 2026-12-08).

## Layout

- `tools/` — pipeline: `extract_features.py` → `train.py` (HGB) / `train_mlp.py` →
  `allocate.py` (Lagrangian bits) → `optimize.sh` (one-pass product) /
  `run_phase2_loop.sh` (closed loop) + `vbv.py` (leaky-bucket shaping), `scene.py`,
  `verify_media.py` (media gate), `ts_arrival.py` (TS pacing audit), `media_sweep.sh`.
- `dataset*/` — training corpora per codec (jsonl: per-GOP features + measured bits + VMAF).
- `models/*.joblib` — trained models (+ `*_eval.json` CV metrics).
- `phase1/` — work dirs & committed verification artifacts (mp4/json; mostly gitignored).

FFmpeg tree: `/dd2/andrei/ffmpeg-docker/ffmpeg-src` (branch `qpmap-qp-probe`; build
`make -j $(nproc --all)`). GPU training on the 2×3090s uses the `gpulock` semaphore.
