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
