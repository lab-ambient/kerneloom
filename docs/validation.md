# Validation and test coverage

This record describes the current source version, verified December 4, 2026.
Software tests, task benchmarks and native runtime conformance cover different properties.

## Software and installation

The full pinned experiment environment passes **258 tests** (including the optional Qualcomm SDK check). The default development environment passes **257 tests with one optional SDK check skipped**. Coverage includes:

- Actual ONNX transformations and five synthetic architecture fixtures.
- Fixed-buffer execution, output ownership, unavailable/failed provider initialization, real kernel-placement checks, condition-specific quality gates, and complete backend-evidence recomputation.
- CPU backend execution and installed-wheel checks; CUDA/TensorRT option and failure tests do not constitute NVIDIA hardware validation.
- Algebraic layout equivalence across groups, strides, dilation and asymmetric padding; residual/output preservation, shared constants, guarded publication and optimizer integration.
- Frozen device plans, partial/ambiguous submissions, evidence tampering, complete quality/timing records and raw-screening recomputation.
- Model and archive boundaries, malformed inputs, batch-row fidelity and bounded metric memory.
- Split contamination, label alignment, classification metrics and per-class quality gates.
- Storage conversion, latency/size budgets, repeated timing and candidate selection.
- CLI behavior, report escaping, failed-candidate records and no-overwrite guarantees.
- Optional native package verification and cleanup when validation fails.
- Joint restoration of independently sensitive branches; budget accounting and seeded search.
- Deterministic stress views, invalid transform rejection, absolute task floors and saved-suite holdout checks.
- Candidate failure after successful clean inference, numerical overflow and complete evidence hashes.

[Cross-platform CI](https://github.com/lab-ambient/kerneloom/actions/workflows/ci.yml)
passed on Linux and macOS with Python 3.12 and 3.13. Ruff checks, source distribution and
wheel builds passed. A clean environment installed the wheel and ran the CLI example outside
the checkout. The website build, TypeScript checks, links and published-data consistency checks
passed; desktop/mobile checks covered accessibility, overflow and evidence downloads.

## Algebraic deployment study

The [low-level study](lowlevel-results.md) retains 348 screening attempts and 324 matched runtime settings. Twelve independent confirmation panels cover two frozen models, three host platforms and two ORT versions. The ORT 1.32.0 x86 panels preserve full-test accuracy/macro F1 while lowering FP32 latency by 18.22% and 12.06%; neither ARM host platform establishes a full-rule win. The additional 80-job Snapdragon CPU study completes both full-data panels; 0/2 corridor proposals pass the full-rule timing gate and no consistent phone acceleration is established. All raw predictions, timings, portable graph hashes and optimized-kernel diagnostics are retained. These are observed CPU results, not future-data, energy, RAM or NPU guarantees.

The installed wheel executes both layout pipelines and independently evaluates a transformed graph from outside the checkout. Ten website checks include source-backed layout claims, every phone control, and preservation of both positive and negative platform outcomes.

## Explicit-backend and NPU confirmation

Two independent CPU confirmation runs retain all three direct controls and both timing boundaries, with full validation/test outputs. The named-CPU repeat observes a 17.67% DSADS host-latency reduction versus FP32 on Xeon 8573C while preserving observed task quality; HAR on EPYC 7763 does not pass the timing gate. Both static-QDQ controls remain faster.

The additional 96 completed Qualcomm cloud jobs cover ten primary frozen graphs and two QNN I/O configurations. All 44,856 labeled evaluations (7,476 distinct source windows reused across configurations), raw profiles, compiled models and output tensors are retained. No strict NPU rewrite win or stable quality-preserving I/O-ablation speedup is established. Tests recompute every archive and reject a rehashed false placement claim. NVIDIA hardware, the actual HONOR phone, energy, sustained thermals and application latency remain unvalidated. See [the complete backend report](backend-results.md).

## Sensor deployment measurements

The [DSADS study](deployment-results.md) evaluates two trained feature-MLP sizes with three
seeds on each platform. It includes all candidate decisions, matched direct ORT/storage
baselines and fresh-process timing measurements.

| Environment | Measured outcome |
|---|---|
| Linux x86_64, three larger models | 74.5% smaller files; 9.5–21.4% lower p50 than ORT FP32; task and resource budgets pass |
| macOS ARM, six models | 49.3–49.8% smaller files; accuracy unchanged; five of six independent resource checks pass |

One ARM run measured 5.2% latency regression; one smaller Linux model had no feasible candidate.
Both are retained. The storage and INT8-only protocols share test subjects, so the storage
comparison is not an independent external test. Equivalent direct recipes produce the same
graphs. No consistent RAM improvement was established.

The [UCI HAR study](../experiments/uci-har/README.md) evaluates a trained classifier over
561 supplied features on 2,947 held-out examples. It includes direct ORT and scikit-learn
baselines. On macOS, all candidates fail the default numerical gates. The Linux reproduction
selects a single-node exclusion but does not establish a speed benefit over ORT FP32.
See the separate device records rather than merging measurements across environments.

## Synthetic workflow example

A seeded, untrained MLP selected dynamic INT8 under the default size objective. Its graph
changed from 410,234 to 104,363 bytes (74.6% smaller). On 24 validation examples, worst relative
L2 was 0.02159 and minimum cosine similarity was 0.999774; discrete outputs matched exactly.

Environment: macOS ARM64, Python 3.12.13, NumPy 2.5.5, ONNX 1.23.2 and ONNX Runtime 1.32.0,
CPUExecutionProvider. Reproduce the workflow using the README quick start and a fresh output
directory. This synthetic result exercises the pipeline and does not establish sensor-task
accuracy or inference speed. Reports capture exact versions and hashes.

## Mixed-precision comparison

[All five search arms](mixed-precision-results.md) are evaluated on six DSADS models.
The macOS run selects dynamic INT8 in every arm; joint search provides no measured selection
advantage over that recipe. Linux reproduces the same selections across all five arms.
In its beam arm, the three larger models have 43.7–46.0% lower p50 than optimized FP32;
the smaller models are slower. These are direct INT8 benefits, not a search-algorithm speedup.
Files shrink 73.11–74.54%, while these size-focused candidates
run slower than optimized FP32 on this ARM machine. This protocol has no latency gate.
A separate engineered three-branch test demonstrates joint-restoration behavior, not a
real-data accuracy result. The untrained mixed-precision TCN demo was also installed from a
clean wheel, run outside the checkout, exported and validated with the native Ambit binary.

## Native runtime conformance

The local Ambit native runtime validated 24 conformance cases each for exported MLP, TCN
and LSTM examples. These compare the selected graph across backends, not its quality relative
to the original model. The attention example failed numerical conformance; the verification
gate rejected export and left no destination directory.

Native ORT 1.23.2 and Python ORT 1.32.0 produced different attention results. Disabling Python
graph optimization brought a sampled output close to native, while extended/all optimizations
diverged. This suggests different optimization paths; a specific fusion/kernel cause is not
established. Use `export-ambit --verify-with /path/to/ambit` on the intended runtime.

## Scope

The trained studies cover feature classifiers and small sequence CNN/TCN/attention classifiers,
not pretrained sensor foundation models.
Pretrained checkpoint validation, retrieval quality, startup cost, energy and clinical
performance are outside this evidence. See [model coverage](models.md) and [methodology](benchmark-methodology.md).

## Structural compression evidence

[The sequence study](sequence-results.md) reuses the exact 12 frozen models and input
fingerprints on macOS ARM and Linux x86_64. Three 12-attempt arms compare tuned direct ORT,
ordinary SVD and activation-weighted SVD. One of 24 model/platform cases meets the strict
size/speed/quality criterion; the other outcomes remain public. A separate-process timing
confirmation supports the positive macOS case. This is not a new external task cohort.

Structural tests cover Conv1D padding/stride/dilation/bias, Gemm alpha/beta/transposed weights,
weighted reconstruction at equal rank, budget matching, workspace limits, atomic publication,
profile failures and execution/hash checks for all frozen checkpoints. A synthetic factor graph
passed Ambit native conformance but failed its original-model quality gate: compatibility only.
