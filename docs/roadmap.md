# Roadmap

Current capabilities: fixed-shape ONNX inspection, runtime compatibility checks, split checks,
actual ORT INT8 candidates, coverage sampling, one-node and joint INT8/FP32 exclusion candidates, per-batch-row
fidelity, latency/size measurement, constraint-based selection and reports. Includes runtime
diagnostics, one-command synthetic examples across five graph families, explicit labeled
classification selection/evaluation, repeated timing, deployment budgets, optional FP16
weight storage with FP32 compute and an optional Ambit package bridge.

Budgeted greedy/beam/random search, explicit seeded noise/offset/gain/dropout suites and
saved-policy held-out stress evaluation are implemented. See the [mixed-precision guide](mixed-precision.md).
These capabilities are not an established original algorithm or a universal robustness guarantee.

A separate [UCI HAR case study](../experiments/uci-har/README.md) provides one real-data feature
classifier example. Its negative selection and latency results are part of the evidence.

The [DSADS study](deployment-results.md) adds six models on macOS ARM and Linux x86_64,
with fresh-process latency/RSS, positive file-size results and retained failed budgets.

Next: vetted pretrained sensor encoder adapters and checkpoint provenance; frozen-head
training protocols and retrieval metrics; stronger held-out contamination audit;
broader process-isolated timing/RSS beyond the DSADS experiment harness; additional hardware
and pretrained encoders. Classification score evaluation is implemented; head training and retrieval
are distinct future capabilities.

Later, only with evidence: bounded recovery training, vector codecs,
measured native frontend/kernels and additional backends. No large pretraining by default.

## Structural capability and remaining research

Calibration-weighted low-rank Conv1D/MatMul/Gemm rewrites and a 12-candidate direct-ORT control
are implemented. The [24 model/platform cases](sequence-results.md) contain one strict win
and retain all failures. This is a useful experimental capability, not comprehensive superiority.
Next priorities: validation-driven layer/rank allocation (the current energy sweep rewrites all
eligible layers together), established pretrained sensor checkpoints, new external cohorts and
embedding/retrieval metrics. Any recovery or adaptive policy needs a new frozen protocol and
independent test evidence; this study's failures must not be optimized against and relabeled as unseen.
