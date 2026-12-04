# Changelog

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
