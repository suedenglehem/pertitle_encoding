# PRD --- Content-Aware GOP Optimizer for FFmpeg

**Project codename:** GOP-VMAF\
**Version:** 1.0\
**Status:** Implementation-ready product requirements draft\
**Target platform:** Ubuntu 24.04, Python 3.12, C/C++ FFmpeg
integration, CUDA-capable NVIDIA GPUs\
**Primary objective:** Improve perceptual video quality at a constrained
bitrate by predicting and controlling encoding decisions at GOP
granularity, using VMAF as the offline quality teacher and validation
metric.

------------------------------------------------------------------------

## 1. Executive summary

Build an FFmpeg-integrated content-aware GOP optimizer that analyzes
video content, predicts encoding complexity and perceptual difficulty,
and recommends or applies encoding controls for each GOP.

The system must support two operating modes:

1.  **VBR constrained-average-bitrate mode:** Allocate bits unevenly
    across GOPs to maximize aggregate perceptual quality while meeting a
    target average bitrate, with configurable peak-rate and VBV
    constraints.
2.  **CBR/VBV-constrained mode:** Maintain a tightly controlled output
    rate and VBV buffer while adapting GOP-level quality/quantization
    decisions to spend available bits where they produce the greatest
    perceptual benefit.

VMAF is the primary quality metric for offline dataset generation, model
training, calibration, and final validation. It is not expected to be
computed by a full reference comparison in the live encoding loop
because the original uncompressed reference is not available to a normal
live transcoder and full VMAF evaluation is too expensive for every
candidate in real time. Instead, the live model predicts quality/bit
demand from content features. Periodic offline VMAF evaluation closes
the training loop.

The user-facing integration should feel like an FFmpeg filter, but the
product must not assume that a normal `AVFilter` can directly
reconfigure every downstream encoder. Implement a filter-based
analysis/control interface plus a supported encoder-control adapter.
Provide an external-controller fallback for encoders that cannot accept
dynamic per-GOP changes.

## 2. Problem statement

Conventional rate control reacts to complexity and buffer state using
encoder-specific heuristics. It does not directly optimize for VMAF and
may distribute bits suboptimally across a long programme. A fixed CRF/CQ
setting can over-allocate bits to easy scenes and under-allocate them to
visually difficult scenes. A strict CBR target may preserve bitrate
compliance but produce avoidable quality fluctuations.

The optimizer should estimate, before encoding each GOP:

-   How difficult the GOP is to encode.
-   How sensitive its visual quality is to quantization.
-   How many bits are likely to be required to reach candidate quality
    levels.
-   How much perceptual quality improvement is expected from additional
    bits.
-   Whether scene cuts, motion, texture, noise, grain, animation, fades,
    or subtitles require special handling.
-   How the current VBV fullness and remaining average bitrate budget
    constrain the decision.

It then chooses a feasible GOP-level target (bits, QP/quantizer range,
or encoder-specific rate-control hints).

## 3. Goals

### 3.1 Functional goals

-   Analyze decoded frames and derive GOP-level content features.
-   Support configurable GOP length in frames or seconds, with
    scene-cut-aware boundary handling.
-   Predict GOP complexity, rate-distortion response, and recommended
    encoding controls.
-   Optimize VBR average bitrate and CBR/VBV-constrained rate
    allocation.
-   Use VMAF as the primary offline optimization target.
-   Support H.264, HEVC, and AV1 through encoder adapters, with a staged
    implementation order.
-   Integrate with FFmpeg filter graphs and CLI workflows.
-   Provide deterministic fallback behavior when the model is
    unavailable, late, or uncertain.
-   Export per-GOP decisions, measured bitrate, VMAF results, model
    confidence, and diagnostics.
-   Support CPU-only inference and CUDA acceleration.

### 3.2 Quality goals

-   Improve aggregate VMAF over a fixed-rate baseline at the same output
    bitrate.
-   Or reduce bitrate while maintaining a specified VMAF target.
-   Avoid severe local quality drops by optionally constraining
    minimum/low-percentile GOP quality.
-   Avoid visible quality pumping at GOP boundaries.
-   Preserve frame count, timestamps, audio/video synchronization,
    colour metadata, interlace characteristics, and subtitle streams.

### 3.3 Performance goals

Initial targets for 1080p input on a supported NVIDIA GPU: - Analysis
must sustain at least real-time throughput for one stream in the target
reference configuration. - Control decision latency must be below 10 ms
per GOP after features are available. - The optimizer must not introduce
unbounded buffering. - The model should support batched inference for
multiple concurrent streams. - Performance targets must be measured
separately for decode, feature extraction, inference, encode, and VMAF
evaluation.

These are engineering targets, not guarantees. The first release must
publish measured throughput for each tested codec, resolution, GPU, and
encoder.

## 4. Non-goals

-   Replacing the codec's internal rate-control algorithm.
-   Guaranteeing identical behavior across NVENC, x264, x265, SVT-AV1,
    and other encoders.
-   Running full-reference VMAF on the live source in real time as a
    prerequisite for each GOP decision.
-   Exhaustively re-encoding every GOP with many candidate parameter
    combinations during live operation.
-   Changing codec profile, level, bit depth, chroma format, colour
    space, or resolution dynamically within a stream.
-   Modifying encoded bitstreams after encoding to repair invalid GOP
    dependencies.
-   Optimizing audio encoding.
-   Claiming that VMAF fully represents human perception in every
    content category.

## 5. Terminology

-   **GOP:** Group of pictures, defined by a random-access/keyframe
    boundary and the pictures that depend on it. Exact structure depends
    on codec and encoder.
-   **Analysis window:** Frames inspected to estimate features for a
    GOP. It may include lookahead frames beyond the GOP boundary.
-   **GOP target bits:** Target coded bits allocated to the GOP,
    excluding or including headers according to the selected accounting
    convention.
-   **VBR:** Variable bitrate with a target average bitrate and optional
    peak/VBV limits.
-   **CBR:** Operational constant bitrate mode, implemented through
    encoder rate control and VBV constraints. It does not mean every GOP
    has exactly the same number of bits.
-   **VBV:** Video buffering verifier model used to constrain coded
    bitrate and decoder buffer behavior.
-   **VMAF teacher:** Offline process that measures candidate encodes
    against the source and generates supervised training labels.
-   **Quality proxy:** A learned estimate of VMAF or rate-distortion
    response from source features, used when a full reference is
    unavailable.

## 6. Users and primary workflows

### User A --- Broadcast/transcoding engineer

Runs FFmpeg on MPEG-TS, MXF, MOV, or MP4 inputs, targets a fixed
delivery bitrate, and wants better quality consistency and VMAF.

### User B --- Offline encoding engineer

Can spend additional compute to train/calibrate profiles for a codec,
encoder version, preset, resolution, and content class.

### User C --- Developer/researcher

Needs reproducible per-GOP feature records, decisions, VMAF
measurements, and model training datasets.

Primary workflow: 1. Inspect source and select codec, encoder, target
bitrate, GOP policy, and rate mode. 2. Run a baseline encode and collect
source features. 3. Optionally run a calibration sweep on representative
material and generate VMAF labels. 4. Train or select a compatible
model. 5. Run optimized encode. 6. Compare bitrate, VMAF, quality
distribution, speed, and VBV compliance against baseline. 7. Export a
machine-readable report.

## 7. Product architecture

### 7.1 Components

**A. FFmpeg analysis filter --- `gop_analyze`** - Receives decoded
`AVFrame`s. - Maintains rolling frame and GOP statistics. - Detects
scene transitions and candidate GOP boundaries. - Computes low-cost
spatial, temporal, motion, texture, noise, and luminance features. -
Optionally uses CUDA for supported feature kernels. - Emits a GOP
feature record and attaches metadata/side data where supported. - Must
pass frames through unchanged.

**B. GOP controller --- `gop_optimize`** - Maintains target average
bitrate budget and VBV state. - Receives GOP features, encoder
capabilities, and user constraints. - Calls the inference runtime. -
Applies feasibility constraints and rate allocation. - Produces a
decision record for the next GOP. - Supports a deterministic heuristic
controller when inference is disabled.

**C. Model runtime** - Initial runtime: ONNX Runtime with CUDA Execution
Provider where compatible; CPU fallback required. - Training: PyTorch. -
Model package includes architecture/version, feature schema, supported
codecs/encoders, training data range, and calibration metadata. -
Inference must be deterministic for a fixed model, feature vector, and
controller state, within documented numerical tolerances.

**D. Encoder adapter** - Translates GOP decisions into supported encoder
controls. - Must query encoder capabilities at startup. - Must never
silently claim a parameter was applied if the encoder ignored it. - Must
expose applied, rejected, clamped, or deferred controls in logs. -
Adapters are separate for NVENC, libx264, libx265, and SVT-AV1.

**E. VMAF evaluation and dataset generator** - Runs candidate encodes
and full-reference VMAF. - Joins frame-level VMAF with GOP/frame
mapping. - Computes GOP-level quality labels and rate-distortion
curves. - Produces versioned training datasets.

**F. Reporting and telemetry** - Per-GOP CSV/JSONL output. - Aggregate
JSON report. - Optional FFmpeg metadata/log output. - Metrics for
bitrate compliance, buffer fullness, model confidence, inference
latency, and fallback use.

### 7.2 Important FFmpeg integration constraint

An ordinary video filter is upstream of the encoder and cannot
universally change encoder-private options on a GOP-by-GOP basis. The
implementation must therefore use one of these mechanisms, selected by
encoder capability:

1.  **Preferred native path:** A small FFmpeg integration patch or
    encoder wrapper that consumes GOP decision side data/control
    messages and maps them to encoder-supported per-frame or per-GOP
    controls.
2.  **Supported adapter path:** A patched or extended encoder API that
    accepts target GOP bits, QP bounds, ROI/quality maps, or equivalent
    controls.
3.  **Fallback segmentation path:** Split at valid random-access
    boundaries and encode segments independently with per-segment
    options, then concatenate/remux safely. This is less suitable for
    seamless CBR and must be clearly labelled as a fallback.

Do not design the core around changing arbitrary CLI options dynamically
from an `AVFilter`. Validate the exact capabilities of each encoder and
FFmpeg version during implementation.

## 8. GOP and lookahead design

### 8.1 GOP length configuration

Support: - Fixed GOP length in frames. - Fixed GOP duration in
seconds. - Maximum GOP length. - Minimum GOP length. - Scene-cut-aware
GOP boundaries. - Closed-GOP preference where required by delivery
workflows. - Explicit keyframe interval and forced keyframe policy.

The optimizer may recommend a GOP length only when the encoder adapter
can safely apply it. Otherwise GOP length is a user-configured
structural constraint and the model optimizes within it.

### 8.2 Lookahead

The model should use future-frame context to improve predictions.
Configure: - `lookahead_frames` - `lookahead_seconds` -
`decision_deadline_ms` - `max_buffered_frames`

The default must avoid excessive latency. If enough future frames are
not available, use current-frame features and a confidence penalty.

### 8.3 Scene cuts

Scene-cut detection must: - Identify hard cuts and gradual
transitions. - Prevent a GOP from crossing a hard cut when scene-cut
splitting is enabled. - Avoid excessive short GOPs due to flashes,
strobe effects, or noisy material. - Log detected cuts and confidence. -
Respect user-forced keyframes.

## 9. Feature engineering

Feature extraction must be codec-independent wherever practical.
Features are aggregated per GOP and optionally per frame.

### 9.1 Required initial features

-   Width, height, pixel format, bit depth, chroma subsampling.
-   Frame rate and time base.
-   GOP frame count and duration.
-   Mean, standard deviation, and percentile luma.
-   Luma histogram and entropy.
-   Spatial gradient/edge density.
-   Spatial activity/texture complexity.
-   Temporal difference and temporal variance.
-   Motion magnitude and motion-vector statistics when available.
-   Scene-cut score.
-   High-frequency energy.
-   Noise/grain estimate.
-   Blockiness/ringing indicators on already-compressed sources.
-   Fade/flash indicator.
-   Subtitle/overlay likelihood (optional feature; must not classify
    sensitive content).
-   Interlace/progressive indicator and field-order metadata.
-   HDR/SDR and transfer/primaries metadata.

### 9.2 Optional advanced features

-   Optical-flow statistics.
-   Saliency-weighted spatial complexity.
-   Region-level texture and motion maps.
-   Encoder first-pass statistics.
-   Hardware encoder motion-estimation statistics, if exposed.
-   Content class probabilities such as animation, sports, film, talking
    head, screen content. These are optional and must not be required
    for correctness.

### 9.3 Feature normalization

-   Version the feature schema.
-   Normalize using training-set statistics stored with the model.
-   Reject incompatible feature-schema versions.
-   Handle missing features explicitly with masks/defaults.
-   Never silently reinterpret feature units.

## 10. Model requirements

### 10.1 Model tasks

The first production model should predict: 1. GOP complexity / expected
bits at a given encoder setting. 2. Expected VMAF or perceptual-quality
proxy at candidate rate-control settings. 3. Marginal quality gain from
additional bits. 4. Confidence/uncertainty for predictions.

The controller uses these predictions to select a feasible target. A
single scalar "best QP" prediction is insufficient for robust VBR
allocation.

### 10.2 Recommended model progression

**MVP:** Gradient-boosted trees or compact MLP using aggregated GOP
features. This establishes a reliable baseline and makes model behavior
easy to inspect.

**V1:** Multi-head PyTorch model: - Head A: predicted log(bits) for
candidate quantizer/quality setting. - Head B: predicted VMAF. - Head C:
predicted low-percentile or worst-frame quality. - Head D:
uncertainty/confidence.

**V2:** Temporal model using per-frame feature sequences
(TCN/GRU/Transformer-lite) and optional spatial maps.

Do not start with a large vision transformer. A small model with robust
labels and accurate rate control is more valuable than a complex model
with poor calibration.

### 10.3 Training labels

For representative source clips: - Encode at multiple QP/CQ/CRF or
quality settings. - Measure actual bits per GOP. - Compute frame-level
VMAF against the source. - Aggregate mean, 5th percentile, 1st
percentile, and minimum VMAF per GOP. - Record encoder, version, preset,
tune, profile, GOP structure, lookahead, AQ, B-frame settings, pixel
format, resolution, and hardware. - Store exact commands and input
checksums.

Training must avoid leakage between adjacent clips from the same
programme. Split train/validation/test by source programme or asset, not
randomly by GOP.

### 10.4 Model portability

A model must declare compatibility keys: - Codec. - Encoder
implementation and version range. - Preset family. - Resolution range. -
Pixel format/bit depth. - GOP structure family. - Feature schema
version.

If compatibility is uncertain, fall back to heuristic control or require
calibration.

## 11. Rate-control optimization

### 11.1 VBR average-bitrate mode

Objective: maximize total perceptual quality subject to a target average
bitrate and optional peak/VBV constraints.

For GOP `i`, the model predicts a rate-distortion curve: - `R_i(q)`:
expected bits at quality/quantizer setting `q`. - `Q_i(q)`: expected
VMAF at setting `q`.

The controller chooses `q_i` to maximize: `sum_i w_i * Q_i(q_i)`

subject to: - `sum_i R_i(q_i) <= total_bit_budget` - optional
rolling-window bitrate constraints - optional peak bitrate - optional
VBV buffer constraints - configured quality floor/low-percentile
guardrail

`w_i` defaults to duration weighting. Optional perceptual weighting must
be explicit and documented.

Use a Lagrangian/budget-allocation solver or bounded dynamic
programming. It should allocate additional bits where predicted marginal
VMAF gain per bit is highest, while preserving feasibility.

For live streams with unknown duration, use a rolling budget controller
with a configurable horizon and conservative reserve.

### 11.2 CBR/VBV mode

Objective: maximize predicted quality while satisfying encoder VBV and
delivery constraints.

Inputs: - target bitrate - maxrate - bufsize - initial buffer fullness
(if known) - muxing overhead reserve - HRD/CPB requirements where
applicable - allowed short-window deviation - target transport rate, if
mux-rate coordination is enabled

The controller must track buffer fullness and predict the bit cost of
each GOP. It may shift bits between GOPs only within the configured VBV
envelope. It must not promise a mathematically flat per-GOP bitrate; CBR
is enforced over the encoder's rate-control and buffer model.

The encoder remains responsible for final legal rate control. The
optimizer supplies target bits, QP bounds, or supported quality hints.
If the adapter cannot enforce a decision, the report must show that
limitation.

### 11.3 Quality-target mode

Optional mode: minimize bitrate subject to: - mean VMAF \>= target - GOP
5th percentile VMAF \>= configured floor, if enabled - peak/VBV
constraints - maximum bitrate constraints

This mode is valuable for file-based VBR delivery and complements the
required VBR/CBR modes.

### 11.4 Stability controls

-   Smooth target changes across adjacent GOPs.
-   Limit maximum QP/quality delta per GOP.
-   Penalize unnecessary GOP-to-GOP quality oscillation.
-   Allow stronger adaptation at scene cuts.
-   Use hysteresis to avoid control chatter.
-   Keep a safety margin for model prediction error.

## 12. Encoder integration and control contract

### 12.1 Common GOP decision structure

The internal decision object should include: - stream identifier - GOP
sequence number - start PTS / end PTS - frame count - requested GOP
target bits - requested average bitrate contribution - QP/quantizer
min/max or encoder-specific quality target - optional ROI/quality map
reference - requested keyframe/scene-cut action (only if supported) -
VBV state before and predicted after GOP - predicted VMAF and
uncertainty - model version and feature-schema version - reason/fallback
code

### 12.2 Adapter capability declaration

Each adapter declares: - dynamic GOP target-bit support - dynamic
per-frame QP support - QP range support - ROI/QP map support - dynamic
AQ support - dynamic GOP/keyframe control support - lookahead control
support - VBV state visibility - reconfiguration latency - controls
requiring encoder restart

### 12.3 Initial encoder support order

1.  **libx264:** MVP reference adapter; validate supported
    reconfiguration and per-frame quality-control behavior.
2.  **NVENC H.264/HEVC/AV1:** High-priority GPU path; use only controls
    supported by the installed Video Codec SDK and FFmpeg wrapper.
    Investigate per-picture QP and ROI maps, and runtime reconfiguration
    limitations.
3.  **libx265:** Add after common controller is stable; validate
    per-picture QP and rate-control behavior.
4.  **SVT-AV1:** Add after x264/NVENC; validate its API and per-picture
    controls.
5.  Other encoders through capability-based adapters.

No adapter may claim full per-GOP CBR optimization until rate-control
and VBV compliance tests pass.

## 13. FFmpeg user interface

### 13.1 Desired filter-graph concept

Illustrative target syntax (not a promise that upstream FFmpeg supports
these options today):

``` bash
ffmpeg -i input.mp4 \
  -vf "gop_analyze=gop=48:lookahead=12, gop_optimize=model=/models/gop-vmaf.onnx:mode=vbr:b=5M" \
  -c:v h264_nvenc -b:v 5M -maxrate 6M -bufsize 12M \
  -c:a copy output.mp4
```

The implementation must provide a real supported way to transfer
decisions to the encoder. If the selected encoder cannot consume
filter-produced decisions, the CLI must reject strict mode or explicitly
use the external-controller/segmentation fallback.

### 13.2 Proposed CLI options

Common: - `gop_len` --- fixed GOP length in frames. - `gop_seconds` ---
target GOP duration. - `gop_min`, `gop_max`. - `lookahead`. - `model`. -
`device=auto|cuda|cpu`. - `mode=vbr|cbr|quality`. - `report`. -
`fallback=heuristic|encoder_default|error`. - `confidence_min`. -
`max_qp_delta`. - `scene_cut=on|off|auto`.

VBR: - `b` / `target_bitrate`. - `maxrate`. - `bufsize`. -
`budget_window`. - `peak_window`.

CBR: - `b` / `target_bitrate`. - `maxrate` (normally equal to target for
strict CBR workflows, subject to encoder semantics). - `bufsize`. -
`initial_buffer_fullness`. - `muxrate` (optional transport-stream
integration). - `vbv_safety_margin`.

Quality target: - `target_vmaf`. - `min_gop_vmaf`. - `max_bitrate`.

The final option names must be consistent with FFmpeg naming conventions
and avoid ambiguous aliases.

### 13.3 Example workflows

**VBR, 5 Mbps average target:**

``` bash
ffmpeg -i input.ts \
  -vf "gop_analyze=gop=48:lookahead=12,gop_optimize=model=gop-vmaf.onnx:mode=vbr:b=5M" \
  -c:v h264_nvenc -b:v 5M -maxrate 6M -bufsize 12M \
  -c:a copy output.mp4
```

**CBR/VBV, 5 Mbps target:**

``` bash
ffmpeg -i input.ts \
  -vf "gop_analyze=gop=48:lookahead=12,gop_optimize=model=gop-vmaf.onnx:mode=cbr:b=5M:bufsize=10M" \
  -c:v h264_nvenc -b:v 5M -maxrate 5M -bufsize 10M \
  -c:a copy output.ts
```

These are illustrative interface examples. Exact working syntax depends
on the implemented FFmpeg patch and encoder adapter. The product must
not ship examples that imply unsupported dynamic control.

## 14. VMAF pipeline

### 14.1 Offline evaluation

Use FFmpeg `libvmaf` with the original decoded source as reference and
the candidate encode as distorted input. Ensure: - identical frame
correspondence - correct timestamps and frame rate - consistent scaling
and pixel format - explicit handling of interlaced content - consistent
HDR/SDR treatment - correct VMAF model selection - no accidental frame
duplication/drop

Record frame-level scores and map them to GOP IDs.

### 14.2 Metrics

Required: - mean VMAF - median VMAF - 5th percentile VMAF - 1st
percentile VMAF - minimum VMAF - VMAF per GOP - total video bitrate -
GOP bit distribution - peak bitrate and VBV compliance - encoding speed
/ FPS - GPU utilization and memory where available

Optional: - VMAF NEG - PSNR - SSIM - MS-SSIM - bitrate-quality curve -
quality fluctuation index

VMAF is the primary objective, but reports must include distribution
metrics so that a high mean does not hide severe local quality failures.

## 15. Real-time operation

### 15.1 Streaming decision loop

1.  Decode frames.
2.  Extract rolling features and detect boundaries.
3.  Accumulate features for the current GOP and lookahead window.
4.  Predict rate-distortion response.
5.  Read current budget/VBV state.
6.  Solve for a feasible GOP target.
7.  Send decision to encoder adapter before the decision deadline.
8.  Observe actual encoded GOP bits and update controller state.
9.  Log prediction error and apply bounded correction to future GOPs.

### 15.2 Latency and buffering

-   Make lookahead configurable and bounded.
-   Provide a low-latency mode with smaller feature windows.
-   Do not wait for VMAF evaluation in the live loop.
-   If the model misses its deadline, use the configured fallback.
-   Expose end-to-end added latency and buffered frames.

### 15.3 Multi-stream operation

-   Support independent per-stream controller state.
-   Share model weights across streams where possible.
-   Batch inference across streams when deadlines permit.
-   Enforce per-stream bitrate/VBV isolation.
-   Avoid one overloaded stream starving other streams.

## 16. Hardware acceleration

### 16.1 CUDA

CUDA-accelerate where profiling demonstrates value: - luma statistics
and histograms - downsampled spatial/temporal features - gradient/edge
maps - motion proxy features - optional optical flow - neural inference
via ONNX Runtime CUDA or TensorRT later

Avoid unnecessary GPU-to-CPU copies. Where possible, consume CUDA frames
or hardware frames directly. Provide CPU fallback for unsupported pixel
formats and filters.

### 16.2 Initial development hardware

Reference development environment: - Ubuntu 24.04 - Python 3.12 virtual
environment for training and tooling - NVIDIA RTX 3090 GPUs for
training/experiments - NVIDIA RTX 4080 Super for inference/feature
experimentation - FFmpeg build with CUDA/NVDEC/NVENC and libvmaf enabled

The software must not hard-code these GPUs. Runtime device discovery and
capability checks are required.

### 16.3 Memory and concurrency

-   Bound GPU memory usage.
-   Allow feature extraction and inference to use separate CUDA streams
    where safe.
-   Support pinned host memory only when beneficial.
-   Avoid retaining full-resolution frames beyond the configured
    lookahead window.
-   Expose queue depth and backpressure metrics.

## 17. Data collection and training toolchain

Deliver a Python package/CLI for: - scanning input assets - extracting
source features - generating encode candidate matrices - launching
encoder jobs - running VMAF - aggregating GOP labels - building
versioned datasets - training and validating models - exporting ONNX
models - comparing model versions

Each dataset row must identify source asset checksum, clip/programme
group, codec, encoder version, settings, GOP ID, feature schema,
measured bits, VMAF labels, and evaluation configuration.

Candidate sweeps should be configurable and bounded. Begin with a modest
QP/quality grid and expand adaptively around promising operating points.

## 18. Observability and reports

### 18.1 Per-GOP JSONL record

Example schema:

``` json
{
  "stream_id": "0",
  "gop_id": 125,
  "start_pts": 600000,
  "end_pts": 648000,
  "frames": 48,
  "features": {
    "spatial_activity": 0.62,
    "temporal_activity": 0.78,
    "motion_mean": 0.41,
    "scene_cut_score": 0.03
  },
  "prediction": {
    "vmaf": 94.2,
    "bits": 312000,
    "uncertainty": 1.4
  },
  "decision": {
    "mode": "vbr",
    "target_bits": 320000,
    "qp_min": 20,
    "qp_max": 30
  },
  "actual": {
    "bits": 316800,
    "vmaf_mean": 94.0,
    "vmaf_p05": 91.2
  },
  "controller": {
    "vbv_fullness_before": 0.54,
    "vbv_fullness_after": 0.51,
    "fallback": false
  }
}
```

The schema is illustrative; final field units and names must be
documented and versioned.

### 18.2 Summary report

Include: - source and output metadata - encoder and FFmpeg versions -
model identity and checksum - mode and target constraints - baseline vs
optimized bitrate - baseline vs optimized VMAF metrics - per-GOP quality
and bitrate charts - VBV/peak-rate compliance - encoding speed and added
latency - fallback and rejected-control counts - reproducibility
information

## 19. Failure handling and safety

-   Invalid or incompatible model: fail clearly or use configured
    fallback.
-   CUDA unavailable: CPU fallback if allowed.
-   Unsupported encoder control: reject strict mode; never silently
    degrade.
-   Model confidence below threshold: use heuristic or encoder default.
-   VBV budget infeasible: prioritize compliance and report quality
    compromise.
-   Scene-cut uncertainty: preserve safe GOP structure.
-   Timestamp discontinuity: reset or reinitialize per-stream state
    safely.
-   Input format change: reconfigure only supported components;
    otherwise stop with clear diagnostic.
-   Encoder restart required: do not restart silently in a continuous
    stream.
-   Missing VMAF model or mismatched reference: mark evaluation invalid.

## 20. Compatibility and media correctness

Must test: - progressive and interlaced sources - 25/50/29.97/59.94
fps - 8-bit and 10-bit - 4:2:0 and 4:2:2 where supported - SDR and HDR
metadata paths - variable frame rate - MPEG-TS discontinuities - scene
cuts, fades, flashes - burned-in subtitles and graphics - audio copy and
A/V synchronization - long-running streams and reconnects

The optimizer must not alter decoded source pixels; it only observes
frames and influences encoding decisions.

## 21. Acceptance criteria

### MVP acceptance

1.  Analysis filter passes video unchanged and emits deterministic GOP
    feature records.
2.  Fixed GOP length and scene-cut-aware boundary modes work.
3.  VMAF dataset generator produces frame-level and GOP-level labels
    with traceable provenance.
4.  A trained baseline model predicts rate and VMAF response with
    documented validation errors.
5.  VBR controller allocates a fixed average bitrate budget across GOPs.
6.  CBR controller tracks VBV state and respects tested encoder
    constraints.
7.  At least one encoder adapter applies real dynamic controls and
    reports what was applied.
8.  If dynamic control is unsupported, strict mode fails rather than
    pretending to optimize.
9.  On a held-out test set, optimized mode improves mean VMAF at matched
    bitrate versus the selected baseline, or reduces bitrate at matched
    VMAF. Target improvement must be set after baseline
    characterization; no universal numeric improvement is assumed.
10. No material increase in dropped frames, timestamp errors, A/V sync
    errors, or decoder incompatibility.
11. CPU fallback and model-unavailable fallback are tested.
12. Reports are reproducible and include all settings.

### V1 acceptance

-   H.264 plus at least one of HEVC/AV1 adapters.
-   CUDA feature extraction and inference.
-   Multiple concurrent streams.
-   Automated regression benchmark suite.
-   Model calibration by codec/preset/resolution.
-   CBR/VBV compliance across long-duration test streams.

## 22. Benchmark methodology

Build a representative corpus with: - sports and fast motion - film/TV
drama - animation - talking heads - news graphics/tickers - screen
content - noisy/grainy footage - fades and scene cuts - subtitles and
lower thirds - SD, HD, and optionally UHD - progressive and interlaced
sources

For every asset: 1. Produce a baseline encode with fixed encoder
settings. 2. Produce optimizer encode at the same average bitrate. 3.
Compare mean, p5, p1, and per-GOP VMAF. 4. Verify actual bitrate and
peak/VBV compliance. 5. Compare speed and latency. 6. Repeat at multiple
target bitrates and presets. 7. Evaluate on held-out programmes, not
merely held-out GOPs.

Primary comparison: - Same codec, encoder version, preset, resolution,
frame rate, bit depth, and bitrate constraints. - Baseline rate-control
mode documented. - VMAF model and preprocessing identical. - Report
confidence intervals across source assets.

## 23. Development plan

### Phase 0 --- Feasibility spike

-   Select exact FFmpeg version/build.
-   Prototype filter-to-encoder decision transport.
-   Test dynamic per-picture/per-GOP controls for libx264 and NVENC.
-   Confirm what can be changed without encoder restart.
-   Validate GOP bit accounting and VBV telemetry.
-   Deliver a capability matrix before committing to the full
    architecture.

**Exit gate:** Demonstrate at least one real encoder control changing
between GOPs, and prove that the applied control can be observed.

### Phase 1 --- Analysis and VMAF dataset

-   Implement filter and feature schema.
-   Implement GOP segmentation and JSONL export.
-   Implement encode sweep runner and VMAF aggregation.
-   Build baseline dataset and reports.

### Phase 2 --- Model and offline controller

-   Train initial multi-output model.
-   Implement rate-distortion prediction.
-   Implement VBR budget allocator and CBR/VBV controller in simulation.
-   Compare predicted versus actual bits/VMAF.

### Phase 3 --- Live encoder integration

-   Implement first encoder adapter.
-   Wire decision deadlines, feedback, and fallback.
-   Add FFmpeg CLI/filter interface.
-   Validate continuous streaming and muxing.

### Phase 4 --- CUDA and additional codecs

-   Accelerate feature extraction and inference.
-   Add NVENC and second codec adapter.
-   Add multi-stream batching and performance tuning.

### Phase 5 --- Production hardening

-   Long-duration tests.
-   Failure injection.
-   Compatibility matrix.
-   Documentation, packaging, versioning, and reproducible benchmark
    release.

## 24. Repository and packaging proposal

``` text
gop-vmaf/
├── README.md
├── LICENSE
├── PRD.md
├── CMakeLists.txt
├── pyproject.toml
├── config/
│   ├── default.yaml
│   ├── vbr.yaml
│   └── cbr.yaml
├── ffmpeg/
│   ├── filters/
│   │   ├── vf_gop_analyze.c
│   │   └── vf_gop_optimize.c
│   ├── control/
│   └── patches/
├── adapters/
│   ├── common/
│   ├── libx264/
│   ├── nvenc/
│   ├── libx265/
│   └── svt_av1/
├── core/
│   ├── feature_schema/
│   ├── controller/
│   ├── rate_allocator/
│   ├── vbv/
│   └── telemetry/
├── cuda/
│   ├── features/
│   └── kernels/
├── ml/
│   ├── training/
│   ├── inference/
│   ├── export/
│   └── models/
├── tools/
│   ├── scan_media.py
│   ├── build_dataset.py
│   ├── encode_sweep.py
│   ├── run_vmaf.py
│   ├── train.py
│   └── benchmark.py
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── media/
│   └── regression/
├── docs/
│   ├── architecture.md
│   ├── encoder-capabilities.md
│   ├── feature-schema.md
│   ├── model-card.md
│   └── benchmarking.md
└── examples/
    ├── vbr/
    ├── cbr/
    └── quality-target/
```

## 25. Risks and open engineering questions

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  FFmpeg filter cannot control        Prove control transport in Phase 0;
  encoder-private options             use adapter/patch or explicit
                                      fallback

  Encoder reconfiguration is limited  Capability matrix; use per-picture
                                      controls where supported

  Model predicts VMAF poorly on       Diverse corpus, uncertainty,
  unseen content                      calibration, conservative fallback

  VMAF labels are expensive           Offline candidate sweeps, adaptive
                                      sampling, cache by checksum

  CBR target conflicts with local     VBV-aware controller and explicit
  quality                             quality/rate trade-off

  GOP boundaries differ from filter   Shared GOP planner and encoder
  assumptions                         feedback

  CUDA frame transfers erase speed    Hardware-frame-aware feature
  gains                               extraction and profiling

  Model overfits encoder/preset       Compatibility metadata and
                                      programme-level dataset splits

  VMAF does not fully reflect         Add quality-distribution metrics
  perception                          and optional complementary metrics
  -----------------------------------------------------------------------

Phase 0 must specifically answer: - Can the selected FFmpeg encoder
adapter accept a new target for every GOP without restarting? - Can the
encoder expose enough feedback to estimate actual GOP bits and buffer
state? - Is per-frame QP/ROI control available for the intended codec
and hardware? - Can the proposed filter and encoder adapter exchange
decisions without violating FFmpeg threading and frame ownership rules?

## 26. Definition of done

The project is done when a user can run an FFmpeg command in VBR or CBR
mode, select GOP length and bitrate/VBV constraints, load a compatible
trained model, and obtain a valid output stream whose GOP decisions are
logged and whose quality/bitrate performance is demonstrated against a
reproducible baseline.

The system must clearly distinguish: - predicted VMAF from measured
VMAF - requested controls from controls actually applied - average
bitrate from peak/VBV constraints - true encoder-integrated operation
from segmented fallback operation

**Core product principle:** VMAF trains and validates the optimizer; the
live controller uses fast content features and a learned rate-distortion
model to make timely GOP decisions.
