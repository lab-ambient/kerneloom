# Changelog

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
- 93 behavioral tests; Python 3.12/3.13 CI on Linux and macOS; clean-wheel installation checks.
- Website, installation and integration guides, downloadable experiment records and machine-readable documentation.
