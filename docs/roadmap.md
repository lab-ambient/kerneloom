# Roadmap

## Current research priority

The [continuous sensor deployment plan](sensor-deployment-research.md) now guides new
research: Android ARM64 hardware measurements first, then causal adaptive inference
against fixed-rate and simple-gate controls, with backend-aware graph work driven by
measured bottlenecks. Cloud Qualcomm profiling can supplement physical-phone tests.
An Android CPU benchmark app and a resumable Qualcomm job adapter now implement the
[device experiment workflow](../experiments/mobile/README.md). Completed authenticated Snapdragon CPU evidence is public; the separate NPU and backend study is tracked in [backend results](backend-results.md). An attached HONOR phone remains a separate, unmeasured deployment target.
Energy, peak-memory and event-delay evidence are separate gates; desktop compression
does not establish wearable deployment. The broader continuous-inference and MCU capabilities remain planned work.
"Hardware-aware Sensor Intelligence Compiler" remains a long-term direction.

## Implemented capabilities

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

Additional research backlog: vetted pretrained sensor encoder adapters and checkpoint provenance; frozen-head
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
Structural research backlog: validation-driven layer/rank allocation (the current energy sweep rewrites all
eligible layers together), established pretrained sensor checkpoints, new external cohorts and
embedding/retrieval metrics. Any recovery or adaptive policy needs a new frozen protocol and
independent test evidence; this study's failures must not be optimized against and relabeled as unseen.

## Explicit accelerator confirmation

The backend runner now implements fixed buffers, synchronized I/O binding, CUDA Graph replay, TensorRT and explicit QNN precision/boundary settings. These are execution configurations around vendor runtimes, not a new kernel library. The same direct graph receives the same settings. NVIDIA hardware validation and sustained phone energy/thermal measurements remain outstanding. Prioritize measured transfer/partition bottlenecks before introducing custom CUDA/Triton kernels; vendor options and optimized Arm kernels already available in ORT belong in the direct baseline.
