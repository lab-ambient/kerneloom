# Validation and test coverage

This record describes the current source version, verified December 3, 2026.
Software tests, task benchmarks and native runtime conformance cover different properties.

## Software and installation

The suite contains **128 passing tests**, covering:

- Actual ONNX transformations and five synthetic architecture fixtures.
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

The trained studies use feature classifiers, not pretrained sensor foundation models.
Pretrained checkpoint validation, retrieval quality, startup cost, energy and clinical
performance are outside this evidence. See [model coverage](models.md) and [methodology](benchmark-methodology.md).
