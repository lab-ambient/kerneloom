# Architecture and evidence boundary

`contracts` validates model/data; `calibration` chooses records; `engine` builds and evaluates
bounded candidates; `metrics` measures fidelity/timing; `bridge` writes an optional Ambit
package; `cli` exposes the workflow. `search` proposes bounded joint INT8/FP32 assignments;
`robustness` validates explicit input stress suites and generates deterministic views.
`factorization` collects calibration second moments and rewrites eligible operators into low-rank
factors; `rewrites` builds guarded algebraic layout, pooling, pointwise and channel-equalization candidates; `recipes` defines matched direct-ORT, structural and algebraic candidate pools. See [algebraic rewrites](algebraic-rewrites.md) for target-dependent kernel evidence. No runtime
reimplementation or training dependency. Shared profiling is reused across energy candidates;
its time is included in the experiment wall clock. See [structural compression](structural-compression.md).

Optimization runs snapshot the reference, preserve every candidate failure in the report,
and never overwrite a previous experiment. Report publication is staged; crashes may leave
an incomplete output directory during final file moves, so report.json is the completion
record. Source files must remain stable while reading (no hostile concurrent mutation defense).

Candidate graph build/execution errors are isolated. A broken reference, malformed dataset,
invalid settings or split leakage aborts the experiment. A smaller graph that fails the declared quality or resource
policy is not selected. Numerical fidelity is the default; classification selection is explicit. Discrete outputs are compared exactly.

The generated graph is not inherently portable across all ORT versions. Record the build
backend and verify against the intended Runtime. The core permits only stock ONNX input
models; downstream tools introducing private operators need an explicit future compatibility
profile rather than an exception hidden in the bridge.

Fidelity uses worst-case relative L2 with a 1e-8 denominator floor and worst cosine across
float outputs and each batch row per invocation. Zero-to-zero cosine is 1; zero-to-nonzero is 0. This can be strict near
zero and can reject otherwise useful candidates. Adjust development thresholds transparently.
We do not substitute representation similarity for labeled task evaluation.

With a stress suite, reference outputs are cached per scenario and candidate outputs are
compared against the corresponding reference. Every declared scenario must pass. A late
stress-execution failure leaves a failed candidate record and removes that graph; it cannot
be selected based on its earlier clean-input metrics. Independent evaluation reloads the
saved suite/policy and audits unperturbed source provenance before generating any stress view.
