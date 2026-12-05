# Changelog

## Unreleased — explicit accelerator execution

- Matched backend confirmation through CPU, CUDA, CUDA Graph, TensorRT and QNN configurations; unavailable or fallback execution is retained as failure.
- Fixed-address I/O, synchronized forward timing, separate host-transfer paths, and complete labeled quality on both execution paths.
- Reproducible three-control frozen-model matrix, raw output archives and offline verification; NVIDIA hardware performance remains unvalidated.
- Explicit QNN HTP precision, graph-finalization and performance policy; frozen single-option graph-I/O offload experiment.
- Independent Linux CPU confirmation retains gains against direct FP32 with matched preallocated buffers; every quality/timing failure remains visible.
- Independent named-CPU replication: retain DSADS Xeon gains, the HAR EPYC timing failure, and all direct static-QDQ controls.
- Complete 96-job Snapdragon NPU/graph-I/O study with full quality, every raw profile, compiled artifacts and offline claim verification; no strict NPU speedup established.

## Unreleased — algebraic layouts and target confirmation

- Opt-in 19-attempt algebraic strategy: guarded Conv1D layout lifting, activation/rank corridor fusion, channel equalization, global pooling and pointwise lowering alongside direct ORT controls.
- Validation-only screening across 12 trained sequence models: 348 attempts, all 84 unsupported/failed outcomes and 324 matched runtime configurations retained.
- Independent frozen-graph confirmation across Linux x86, Linux ARM64 and macOS ARM64 with ORT 1.23.2 and 1.32.0; publish positive and negative results, complete quality, raw timing and kernel diagnostics.
- Bounded sampled-window extraction without full activation padding, plus atomic validation-before-publication of algebraic graphs.
- Two complete five-arm Snapdragon CPU panels: 80 hardware jobs, 37,380 labeled input evaluations, all raw traces, load/memory telemetry and supplemental workload timings; no consistent phone acceleration established.
- Portable graph evidence, credential-free recomputation and installed-wheel layout execution/evaluation checks.
- Hardware-dependent x86 latency gains with unchanged observed FP32 task quality; no universal ORT, NPU, energy or RAM superiority claim.

## Unreleased — structural compression and sequence evidence

- Calibration-weighted low-rank Conv1D, MatMul and Gemm rewrites, with ordinary SVD as an ablation.
- Matched 12-attempt structural and tuned-direct-ORT grids, including calibration/dtype/range controls.
- Twelve trained CNN/TCN/attention checkpoints, exact data fingerprints and a no-training reproduction path.
- Complete macOS ARM / Linux x86_64 study: 24 model/platform cases, three arms, all failures and lossless raw evidence.
- One scoped positive result over tuned ORT, with separate-process confirmation; no universal-speedup claim.
- Structural operator, failure, workspace, artifact and published-evidence regression coverage.

## Unreleased — budgeted mixed precision

- Joint INT8/FP32 exclusion search with measured sensitivity, bounded greedy/beam proposals and a seeded random baseline.
- Explicit deterministic noise, offset, gain and input/mask dropout suites; every scenario participates in quality acceptance.
- Saved-suite and quality-policy reuse during independent evaluation, optional absolute classification accuracy floors.
- One-command mixed-precision demo, precision-plan/operator evidence and per-scenario HTML reports.
- Frozen six-model, five-arm, two-platform DSADS comparison with complete compressed records and matched direct ORT baselines.
- Regression coverage for joint sensitive-layer restoration, stress determinism, invalid contracts and holdout protection.


## 0.1.0a1 — unreleased

The first version of Kerneloom provides a complete offline ONNX optimization workflow.
The version identifies the source package; no PyPI release is published.

### Optimization and evaluation

- Fixed-shape ONNX inspection, dataset contracts and split-contamination checks.
- Dynamic INT8, static QDQ, bounded node exclusions and optional FP16 weight storage with FP32 compute.
- Numerical fidelity or explicit classification policies, per-class recall gates, size and latency budgets.
- Repeated CPU timing, independent task evaluation, provenance and HTML/JSON reports.
- Runtime diagnostics and one-command examples for MLP, Conv, TCN, LSTM and attention graphs.
- Optional Ambit packages with native conformance verification before export completes.

### Evidence and distribution

- UCI HAR and six-model DSADS studies with matched direct baselines, complete outcomes and reproducible protocols.
- Separate macOS ARM and Linux x86_64 measurements, including failed quality and resource checks.
- 128 behavioral tests; Python 3.12/3.13 CI on Linux and macOS; clean-wheel installation checks.
- Website, installation and integration guides, downloadable experiment records and machine-readable documentation.
