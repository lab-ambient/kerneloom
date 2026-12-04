# Sensor deployment budgets: six-model DSADS study

On macOS ARM, Kerneloom's storage candidate reduced ONNX file size **49.3–49.8%** across six trained models,
with **unchanged test accuracy** in all six. Five of six independent measurements met the
predeclared ≤5% p50 regression budget; one measured **5.2% regression** and is a failed
confirmation. This is a file-size benefit with FP32 compute, not an inference speedup or
model-memory reduction claim. All six also passed the default numerical fidelity limits.

## Optimization capabilities

- Optional `quality_policy: classification`: validation labels explicitly gate accuracy,
  macro F1 and per-class recall. Exact discrete outputs remain mandatory; numerical fidelity
  is always reported. The default fidelity policy remains unchanged.
- Optional `max_latency_ratio` and `min_size_reduction`: reject smaller-but-too-slow candidates.
- `timing_rounds` records repeated timing summaries instead of relying on one short run.
- Optional `include_fp16_storage`: store eligible constant weights as float16, then explicitly
  Cast back to float32. ORT can fold these constants at load time. No FP16 compute is promised.

This is a standard storage representation, not a novel kernel. The direct storage baseline
uses the same transform and is byte-identical to the corresponding Kerneloom candidate.
Differences between their microsecond timings are noise, not a framework advantage.

## Experiment protocols

[Protocol v1](protocol.json) was committed before running the first study. Training uses
subjects 1–4; calibration subject 5; selection validation subject 6; test subjects 7–8.
Models are 225→128→64→19 and 225→512→256→19, each trained with seeds 7,19,43 and 40 fixed epochs.
The baseline reaches the iteration limit; warnings are retained. Six models are reported,
with no best-seed filtering or architecture search.

V1 requires at most 1 percentage point loss in accuracy and macro F1, at most 5 percentage
points per-class recall loss, ≥10% file reduction and ≤5% p50 regression. All six ARM runs
rejected the INT8-only search. Raw results: [v1](results-int8-macos.json).

[Protocol v2](protocol-storage.json) includes the FP16 storage recipe, using the same trained
references, data splits and acceptance thresholds as the INT8-only protocol. It was declared
and committed after observing INT8 validation latency failures and before running the storage
comparison. Both protocols share test subjects: **this is not an independent external test**.
No test-driven threshold or training hyperparameter changes were made.
Raw results: [storage-inclusive protocol](results-storage-macos.json).

Selection is committed before test evaluation. Test outcomes never reselect the model.
One selected model missed the independent latency budget; selection does not guarantee
performance on later runs or devices. All candidate gates, failed selections and raw timing
rounds remain available. The UCI HAR study has its own results and protocol.

## Data and preprocessing

[UCI Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily),
DOI [10.24432/C5C59F](https://doi.org/10.24432/C5C59F), CC BY 4.0.
Credit: Billur Barshan and Kerem Altun (2010). The official archive contains 9,120 windows,
each 125×45 sensor values, from 8 people and 19 activities. Archive SHA-256 is pinned in code.
No arbitrary zip extraction occurs; only the declared filenames are read.

Each window becomes per-channel mean, population standard deviation, min, max and RMS (225
features). StandardScaler fits **training subjects only**. Both feature extraction and scaling
are outside inference timing. Scaler parameters are saved next to models and must accompany
real deployment. The ONNX input is preprocessed features, not raw IMU.

Counts: 4,560 training, 1,140 calibration, 1,140 validation, 2,280 test. IDs, subjects and exact
input duplicates are checked across every pair of splits. This does not detect all near duplicates.

## Reproduce

From the repository root:

```sh
uv sync --locked
uv run --with-requirements experiments/dsads/requirements.txt \
  python experiments/dsads/run.py --out artifacts/dsads-v1
uv run --with-requirements experiments/dsads/requirements.txt \
  python experiments/dsads/storage_followup.py \
  --previous artifacts/dsads-v1 --out artifacts/dsads-v2
```

The first command downloads ~163 MB and verifies its hash. Use fresh output directories;
model weights, scaler, manifests, labels, reports and worker measurements remain under
`artifacts/`. No GPU, paid compute or third-party pretrained checkpoint is used. This source
study does not establish support for sensor foundation models or SOTA activity recognition.

## Measurement boundaries

Each inference path is measured in its own fresh Python process with one ORT CPU thread,
100 warmup calls and 1,000 measured calls per round, five rounds. Path order is seeded and
shuffled. Each displayed p50/p95 is the median across rounds. This excludes training, session
load, feature extraction and scaling; it is not end-to-end sensor latency. CPU scheduling and
frequency are uncontrolled, so small differences must not be advertised as speed improvements.

RSS is whole-process peak memory (including Python/sklearn/ORT imports and input arrays),
with pre-session and post-load peaks recorded. It is not model-only RAM. No consistent memory
improvement was established. Storage casts may affect startup or temporary allocations;
startup time and energy are not measured. Float16 weight rounding may harm other models,
especially extreme scales; non-finite conversion is rejected and every candidate needs evaluation.

Task gates and representation gates answer different questions. The classification mode is
not appropriate for embeddings without an actual classification head. Validation classes
without support cause rejection. Per-class recall is checked to avoid hiding minority failures.

## Comparisons

The measured paths are optimized ORT FP32, matched direct ORT dynamic/static INT8, direct FP16
weight storage with FP32 compute, and Kerneloom's selected graph. Matching direct baselines are
reported alongside the selection. No OpenVINO/TensorRT/ExecuTorch superiority is claimed.
Kerneloom selects among quantization and storage representations under explicit deployment
budgets. Manually configuring the identical transform achieves the same representation and
backend behavior; the toolkit provides automated comparison, selection and evidence capture.

## Linux protocol reproduction

[GitHub Actions run](https://github.com/lab-ambient/kerneloom/actions/runs/47245807625)
executed both fixed protocols without changing budgets. Full records:
[v1 INT8](results-int8-linux.json), [v2 storage-inclusive](results-storage-linux.json).
Three larger models selected dynamic INT8 (74.5% smaller; 9.5–21.4% lower p50 than ORT FP32
in v2) and passed independent task/resource checks. Two smaller models selected FP16 storage
and passed; the third had no feasible candidate on validation and was not reselected after test.
The equivalent direct INT8 baseline uses the same graph; no advantage over that recipe is claimed.
The hosted runner CPU model was not captured. Linux retrained its own references with the same
protocol; this is not a same-binary cross-device comparison. See the generated
[complete tables](../../docs/deployment-results.md) for all baselines and failures.
