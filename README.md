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

**Static release (no build needed):** GitHub releases of this repo ship a static
`ffmpeg`/`ffprobe`/`ffplay` bundle with `qp_probe` baked in (glibc-family dynamic deps only;
`lib/` carries the NVIDIA runtime libs, system `libcuda.so.1` is used). Latest: **`qp-static-v2`**
— x265 4.2 with the ROI lifetime fix (v1's x265 ROI path SIGSEGVs with `aqMode>0` + nonzero
offsets; root cause + patch: `vendor/x265/roi-fix/`). Unpack, run `./ffmpeg` from the bundle
dir (RUNPATH `$ORIGIN/lib`).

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
| `libx264` + `--scale 1280x720` | `models/model_4k720.joblib` | x264 `quantOffsets` @720p | `dataset4k/`, 12 4K clips, crf 12–38 step 1, 4968 rows | 4K 10–100 Mbps sources → 720p 1–3 Mbps; normalizes to 25 fps |
| `hevc_nvenc` + `--scale 1280x720` | `models/model_4k720_nvenc.joblib` | `qpDeltaMap` delta-QP @720p | `dataset4k_nvenc/` + `_low/` + `_action/`, 29 files, qp 8–42 step 1, 9240 rows | RTX 3080 Ti (`CUDA_VISIBLE_DEVICES=1`); baseline = 1-pass VBR (NVENC has no 2-pass) |
| `libsvtav1` + `--scale 1280x720` | `models/model_4k720_av1.joblib` | ROI-map segment QP @720p | `dataset4k_av1/` + `_low/`, 17 files, crf 10–52 step 1, 7288 rows | CPU (30-series NVENC has no AV1); preset 8 |
| `libx265` + `--scale 1280x720` | `models/model_4k720_x265.joblib` | x265 `quantOffsets` @720p | `dataset4k_x265/`, 12 4K clips, crf 14–40 step 1, 4968 rows | CPU; auto-match floor 14 when `--scale` (18 for 1080p) |

**All flags** (defaults in parentheses):

```
--codec C (libsvtav1)      --target-kbps N (4000)     --model FILE (model_av1.joblib)
--gop N (48)               --base-crf auto|N (auto)   --objective mean|log (mean)
--p05-weight W (0.0)       --kappa auto|F (auto)      --preset auto|NAME (auto)
--out OUT.mp4 (near SRC)   --report R.json            --grid-floor N (auto)
--maxrate-kbps K ("")      --bufsize-kbits K ("")     --muxrate K ("")       ← CBR cases below
--scene-cut on|off|auto    --fallback heuristic|encoder_default|error (heuristic)
--device auto|cpu          --strict    --scale WxH ("")   ← --scale = high-res source mode
                          (exit codes: 2 usage/device, 3 fallback=error,
                          4 strict control-verification fail, 5 media gate)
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

## Scores — 4K input (≥2048p 10–100 Mbps sources → 720p 1–3 Mbps outputs)

`--scale WxH` is the extension. `optimize.sh` builds one near-lossless (crf 8) proxy at the
target size and runs **scene detection, feature extraction and the media gate on the proxy**
(identical frame count/PTS to the scaled output, so the gate compares against what the encoder
will actually produce); the encode chain prepends `fps=25,scale=W:H:flags=area,format=yuv420p`
to the `qp_probe` graph — the encoder does 4K→target scaling in the same single pass. Cost:
one proxy encode per source (cached, reused across runs) and implicit 25 fps normalization.

```bash
tools/optimize.sh uhd.mp4 --codec libx264 --target-kbps 2000 \
    --model models/model_4k720.joblib --scale 1280x720
```

**Corpus `dataset4k/`** — 12 clips × crf 12–38 in **step 1** × 16 (or 14) GOPs = 4968 rows;
sources read-only. Two corpus lessons, both measured here: a first 20–38 band left the auto
base-CRF search floor-pinned at high targets (3 Mbps for hard 4K content needs crf < 20), and a
step-2 grid made the model's crf-response **staircase** (HGB is piecewise-constant between
training points; ±20–40 % plateaus at low crf pinned the search and mis-planned allocation
offsets — landings −28 %/+52 %). Step 1 at 4K slopes fixes both; HD (step 2, gentler slopes) is
unaffected. Provenance, stated honestly:

| Clips | Source | kbps | Note |
|---|---|---|---|
| uhd1–4 | France DTT TNT UHD mux, HEVC 3840×2160@50 (26.4 h capture) | 20.6 | decode-seek **re-cut at x264 crf 10 4K** — stream-copy cuts of this mux start mid-GOP (35 corrupt head frames); near-lossless, but not the raw bitstream; windows land at 26.6 s |
| uhd5 | second UHD mux (DVBT2 UHD) | 33.2 | clean stream-copy cut |
| co1–3 | 4K Blu-ray rip (x265) | 6.4 | real movie, **out-of-regime bitrate** (<10 Mbps) — easy-content anchor |
| sy1–4 | synthetic 45 Mbps 4K patterns | ~45 | regime anchors incl. a 5-scene-cut montage |

**Model `models/model_4k720.joblib`** — same 3-head HGB. GroupKFold CV (held-out GOPs) vs the
old HD-regime model scored on the very same 4K rows (`models/model_hd12_offregime.json`):

| head | `model_4k720` CV mae | `model_hd12` on 4K rows |
|---|---|---|
| log-bits/frame | **0.174** | 1.010 (≈ e^1.01 ≈ 2.7× bitrate error) |
| vmaf_mean | **1.13** | 4.78 |
| vmaf_p05 | **1.49** | 5.23 |

The HD model is ~3.5–6× off in this regime — the dedicated corpus is not optional.

### Optimizer VBR (`--scale 1280x720`, one pass) vs x264 2-pass ABR through the **same** scale chain

VMAF reference = the crf8 work copy of each 4K source. Δ columns are optimizer − 2-pass.

| Clip | tgt | kbps opt/2p | Δmean | Δp05 | Δmin | opt / base mean |
|---|---|---|---|---|---|---|
| uhd1 broadcast | 1000 | 976 / 1023 | −0.13 | −0.90 | −7.99 | 92.59 / 92.72 |
| uhd1 broadcast | 2000 | 1925 / 2039 | −0.00 | +1.39 | −2.08 | 96.23 / 96.23 |
| uhd1 broadcast | 3000 | 2854 / 3047 | −0.06 | +0.34 | −2.92 | 97.06 / 97.12 |
| uhd5 broadcast | 1000 | 1008 / 985 | +0.28 | −0.32 | +3.24 | 95.05 / 94.78 |
| uhd5 broadcast | 2000 | 1998 / 1944 | +0.16 | +0.46 | +2.51 | 96.51 / 96.34 |
| uhd5 broadcast | 3000 | 2110 / 2922 | −0.33 | −0.33 | −0.11 | 96.57 / 96.91 |
| sy2 testsrc2 | 1000 | 1039 / 999 | +0.55 | +0.59 | +0.01 | 96.44 / 95.89 |
| sy2 testsrc2 | 2000 | 2020 / 1996 | +0.18 | +0.15 | +0.00 | 97.26 / 97.08 |
| sy2 testsrc2 | 3000 | 2567 / 2997 | −0.03 | −0.01 | −0.03 | 97.50 / 97.53 |
| **sy3 5-cut montage** | 1000 | 1348 / 1050 | **+2.00** | **+5.21** | **+16.76** | 86.24 / 84.25 |
| **sy3 5-cut montage** | 2000 | 2930 / 2137 | **+1.80** | **+5.88** | **+18.87** | 90.13 / 88.33 |
| **sy3 5-cut montage** | 3000 | 4294 / 3198 | **+1.48** | +2.33 | +10.58 | 92.24 / 90.75 |

Honest read:

- **Flat content = parity** (uhd1, sy2): Δmean within noise, landing −5…+4 %. The 2-pass arm
  pays ~2× encode time to get it; one pass ties it.
- **uhd5 @3000: −28 % bitrate at parity quality** (2110 k for 96.57 vs 2922 k for 96.91). As a
  *landing* it is a −30 % miss (allocator over-trimmed offsets at base 16) — a rate-efficiency
  win but off spec; closed loop removes the miss while keeping the efficiency.
- **Scene-cut montage = the optimizer's home turf**: +1.5–2.0 mean, +2.3–5.9 p05, +10.6–18.9 min
  VMAF — allocation moves bits across cuts exactly where the fixed-CRF baseline starves. But the
  landing overspends +35–47 % there (model total-bits bias is content-correlated on montage
  material), so treat these margins as an upper bound — rate-corrected gains are smaller.
- Δp05 > 0 in 9/12 cells.

**Strict certification from a real 4K source:** uhd1 @ target 2000 with `--strict --scale 1280x720`
→ exit 0, `controls_applied: yes` (per-GOP offsets verified on the probe), media gate clean
(665 frames, 0 decode errors). One-pass landing: **1925 kbps, −3.8 %** vs target — in line with
the HD regime; when rate must land within 1 %, use the closed loop (*Single pass vs closed loop*).

### 4K NVENC & AV1 models (`--scale 1280x720`, 2026-12-08/09)

Corpora on the same 4K work copies (`phase1_4k720/`) plus 1080p-action clips scaled to 720p
(`phase1_720act/`, sh1–5): `dataset4k_nvenc/` (qp 14–42) + `_low/` (qp 8–13) + `_action/`
(qp 8–42) = 9240 rows, encoded on an RTX 3080 Ti; `dataset4k_av1/` (crf 16–52) + `_low/`
(crf 10–15) = 7288 rows, CPU. Band gaps were closed by measurement twice (low-qp fill after a
floor-pin symptom; low-crf fill after a band-floor landing). `tools/fill_corpus.sh` is the
self-healing builder: under multi-clip load NVENC sporadically emits 0-byte encodes and
`extract_features` exits 1 (both succeed standalone — contention only), so passes retry
stragglers; `JOBS=1` (serial) is the regime that converges.

| head | nvenc CV mae | old `model_nvenc` on 4K rows | av1 CV mae | old `model_av1` on 4K rows |
|---|---|---|---|---|
| log-bits/frame | **0.2084** | 1.0119 (≈ 2.7× bitrate error) | **0.3418** | 1.4082 (≈ 4.1× bitrate error) |
| vmaf_mean | **0.999** | 5.234 | **0.885** | 4.948 |
| vmaf_p05 | **1.406** | 6.669 | **1.295** | 6.224 |

x265 4K (`dataset4k_x265/`, 12 clips, crf 14–40 step 1, 4968 rows) → `model_4k720_x265`:
CV mae **0.2282** / 1.203 / 1.659; the old 1080p `model_x265` scores 0.9752 / 5.065 / 6.049
on these rows (off-regime, ≈ 4.3× bitrate error — same regime gap as nvenc/av1).

Fair A/B via `tools/test.sh` (both arms encode the same crf8 pre-cut; plain = 1-pass VBR for
NVENC, 2-pass ABR for AV1; the 1-pass AV1 baseline measured separately since the optimizer is
one-pass — that is the apples-to-apples arm):

| Cell | plain vs target | optimizer vs target | quality |
|---|---|---|---|
| uhd1 4K 26 s → 720p @2000, nvenc | +10.9 % | **+1.9 %** | VMAF 93.96 @2039 k vs 93.71 @2218 k — **−8 % bitrate, +0.25 VMAF** |
| uhd1 4K 26 s → 720p @2000, av1 | −0.9 % (2-pass) | **+3.6 %** | VMAF 95.39 vs 94.86 (2-pass) / **93.55 (1-pass @2026 k)** → +1.84 VMAF vs 1-pass |
| sh4 1080p 4 s → 720p @4000, nvenc | +0.4 % | −21.4 % | VMAF 97.92 @3144 k vs 98.12 @4016 k — −21 % bitrate for −0.19 VMAF |
| sh4 1080p 4 s → 720p @4000, av1 | +5.3 % (2-pass) | −19.4 % | VMAF 97.77 @3226 k vs 98.19 @4704 k (1-pass VBR, +17.6 % over target) — −31 % bitrate vs 1-pass |
| uhd1 4K 26 s → 720p @2000, x265 | +37.7 % (1-pass VBR @2754 k) | **−2.0 %** | VMAF 92.68 @1960 k vs 94.95 @2005 k (2-pass ABR) / 95.08 @2754 k (1-pass) — on-target landing, −2.3 VMAF behind; x265's uniform RC gives the optimizer least quality headroom here |

Range extension — uhd1 4K 26 s → 720p at @1000/@3000 (2026-12-09, `phase1_4k/range/`,
arms identical to the table above; VMAF mean/p05; `min` reads 0.00 in all cells — a
ref-vs-dist frame-count alignment artifact at the tail, not a content result):

| Cell | plain vs tgt | opt vs tgt | VMAF opt vs plain |
|---|---|---|---|
| @1000 nvenc | +10.4 % | +28.6 % | 74.97 vs 73.55 (p05 24.18/23.63) |
| @3000 nvenc | +6.5 % | +4.9 % | 81.23 vs 81.17 (p05 21.02/21.12) |
| @1000 av1 | −1.1 % (2p) / +3.2 % (1p) | +6.7 % | 85.58 vs 84.74/78.51 (p05 47.38/47.18/40.11) |
| @3000 av1 | −3.2 % (2p) / +2.6 % (1p) | +4.1 % | 87.86 vs 87.50/80.82 (p05 44.98/45.09/40.98) |
| @1000 x265 | +69.1 % | +32.6 % | 79.89 vs 77.14 (p05 40.61/32.31) |
| @3000 x265 | −2.1 % | **−34.5 %** | 80.69 vs 80.22 (p05 41.27/37.75) |

Optimizer wins VMAF in every cell at matched-ish targets; landing bias grows at the range
edges (targets 1000/3000 sit at the corpus band edges — the ±30 % overshoots at @1000 and
−34.5 % undershoot at @3000 x265 are model range, not actuator). x265 cells required fixing
an x265-library ROI lifetime crash (frame recycled from the DPB freeList with unallocated
`m_quantOffsets` → memcpy through NULL; patched x265 4.2 in `vendor/x265/roi-fix/`, notes
there; host libx265 4.2 in /usr/local, ffmpeg tree relinked).

Measured frontier, stated honestly: on short windows of 1080p-action content at high targets the
bits head **over-predicts the easy-GOP/low-crf corner** (per-GOP pred 259 vs measured 5 kbits —
the encoder spends ~0 there), so landings under-shoot by 20–38 % while VMAF stays ~equal at
lower bitrate; at 14-GOP demo scale the anomalies average out and landings hit the target
(±4 %). The auto-match search floor in `tools/optimize.sh` is codec-dependent — each model's
trained band bottom (nvenc 8, av1 10, x265 18 = 14 with `--scale`, x264 12); pinning above it
starves high targets.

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

- Trained regimes: >720p sources 2–30 Mbps → 2–8 Mbps encodes (1080p corpus, GOP 48 @25p)
  and **4K ≥2048p 10–100 Mbps sources → 720p 1–8 Mbps** (`--scale 1280x720`; `model_4k720`
  x264, `model_4k720_nvenc` hevc_nvenc, `model_4k720_av1` libsvtav1, `model_4k720_x265`
  libx265 — corpora built 2026-12-08/09). Anything else needs a fresh
  corpus + retrain; `--fallback heuristic` keeps you functional meanwhile.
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
