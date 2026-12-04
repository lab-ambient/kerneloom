# Layout, kernel-fusion and runtime study

**Real, scoped latency improvements—not smaller-file proxies.** On independent AMD EPYC 9V74 runners using the repository’s locked **ORT 1.32.0**, the frozen layout-corridor candidates reduce median latency by **18.22% for HAR CNN/19** and **12.06% for DSADS TCN/7**, with the same full-test accuracy and macro F1 as direct ORT FP32. Both pass the five-round >5% range-separation rule. An earlier ORT 1.23.2 confirmation on EPYC 9V45 measured 21.88% lower latency for the CNN.

The result is hardware-dependent. Neither ARM platform establishes a full-rule win in either ORT version. In ORT 1.32.0, three ARM panels regress by 1.23–3.27%; macOS TCN improves 2.38% but fails timing separation. In ORT 1.23.2, all four ARM panels are 1.04–2.36% slower than FP32. Direct static QDQ is faster than the proposed FP32 rewrites but loses test quality. This study does not establish a universal advantage over ORT, a new quantization algorithm, or an energy/RAM improvement.

[Use the opt-in algebraic optimizer](algebraic-rewrites.md) · [Prior temporal experiment](temporal-tail.md) · [Prior complete cloud study](qualcomm-results.md).

## What we investigated

| Layer | Implemented or measured | What the evidence establishes |
| --- | --- | --- |
| Tensor layout | Lift Conv1D to Conv2D with singleton height or width | A backend can select different kernels without dropping temporal samples |
| Fusion boundaries | Commute ReLU through singleton Squeeze; bypass matching rank conversions | The x86 CNN corridor eliminates redundant layout boundaries and enables fused activations |
| Channel ranges | Established cross-layer equalization before layout/quantization | Tested as a candidate, not claimed as a novel algorithm or universal improvement |
| Operator algebra | Full spatial mean to global pooling; pointwise Conv to MatMul | Pooling was screened; current checkpoints have no eligible pointwise Conv targets, retained as unsupported outcomes |
| Quantization | Eight direct controls, three recipes per rewritten graph | FP32, dynamic INT8 and several static activation/signedness/calibration configurations remain visible |
| Calibration workspace | Gather only sampled convolution windows, with a separate 64 MiB extraction guard | Preserves padded-window values without allocating the full padded activation; an offline workspace safeguard, not measured inference-RAM savings |
| Host runtime | Threads 1/2/4, arena and memory-pattern toggles, ordinary run versus prebound input/output | Identical settings grid for both arms; configuration gains are also available to direct ORT |
| Backend diagnostics | Optimized graph operators and 64 instrumented calls per graph | Diagnose selected kernels and reorder boundaries; instrumented duration is not used as benchmark latency |
| Deployment confirmation | Frozen five-arm panels on independent x86 and ARM runners; Qualcomm CPU jobs | Target-specific evidence with full task evaluation; no claim about NPU, microcontrollers, power or battery |

We inspected generated graphs, execution boundaries, calibration choices and measured kernels. This is not a line-by-line audit or reimplementation of ORT/MLAS, a custom SIMD kernel, or a claim that every possible low-level optimization has been exhausted.

## Validation-only screening: all 12 models

Two datasets × CNN, residual TCN and compact attention × seeds 7/19. The frozen protocol contains **348 attempts: 264 executed and 84 unsupported/failed**, with every outcome retained. Nine models have an eligible rewritten proposal. Three HAR models have no eligible baseline under the absolute 75% accuracy floor across every condition; they are not silently removed or given relaxed thresholds.

Selection uses the validation split only: clean, Gaussian noise σ=0.03, gain 1.05, and first-channel mean imputation. Candidates must have zero observed accuracy and macro-F1 loss, at most five percentage points per-class recall loss, and accuracy ≥75% in every condition. Before quantization, transformed logits must also match the reference at atol=rtol=0.0001. These are observed finite-data checks, not guarantees on future sensor data.

All ORT graph optimizations remain enabled. Each executed graph has five shuffled timing rounds, 50 warmup calls and 300 measured calls per round, one thread, resident session, the same first validation input. The following table uses the median of round medians. Negative reductions mean slower. Every selected direct recipe below is FP32 because other recipes did not pass all zero-loss validation gates.

| Dataset | Model / seed | Selected transform | Direct µs | Proposal µs | Latency reduction |
| --- | --- | --- | ---: | ---: | ---: |
| HAR | CNN / 7 | No eligible baseline | — | — | — |
| HAR | CNN / 19 | Height layout | 49.654 | 44.937 | 9.50% |
| HAR | TCN / 7 | No eligible baseline | — | — | — |
| HAR | TCN / 19 | No eligible baseline | — | — | — |
| HAR | Attention / 7 | Height layout | 74.160 | 74.020 | 0.19% |
| HAR | Attention / 19 | Height layout | 73.989 | 73.999 | −0.01% |
| DSADS | CNN / 7 | Equalize + height layout | 73.510 | 70.716 | 3.81% |
| DSADS | CNN / 19 | Height layout | 73.365 | 70.767 | 3.54% |
| DSADS | TCN / 7 | Equalize + height layout | 124.337 | 116.815 | 6.05% |
| DSADS | TCN / 19 | Equalize + height layout | 124.381 | 116.896 | 6.02% |
| DSADS | Attention / 7 | Height layout | 83.876 | 84.397 | −0.62% |
| DSADS | Attention / 19 | Height layout | 84.102 | 84.872 | −0.92% |

These are screening measurements, not independent proof. [Frozen protocol](../experiments/mobile/lowlevel/protocol.json), [complete screening records](../experiments/mobile/results/lowlevel-validation/) and [workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47442860097) include all recipes, failures, confusion matrices, numerical checks and raw timings.

## Why the second rewrite helped x86

The first lifted CNN graph selected packed-layout convolution kernels but introduced three Unsqueeze, three Squeeze, three unfused ReLU and repeated reorder operations. Kernel diagnostics motivated a prespecified corridor pass: move ReLU before the squeeze and bypass inverse Squeeze→Unsqueeze pairs. Preserve rank conversions needed by residual branches and exposed outputs.

The resulting x86 CNN optimized graph has one entry Unsqueeze, three NCHWc convolutions, one ReorderOutput and one Squeeze, followed by the original reduction and classifier. The portable output remains standard ONNX; NCHWc is an internal backend choice. This changes kernel execution and memory movement without reducing parameters, temporal positions or receptive fields.

The two initial proposals were frozen before test inference, ranked by validation speed ratio while preferring distinct architectures: HAR CNN/19 and DSADS TCN/7. Exactly one corridor follow-up was appended to each, using validation quality/equivalence gates and no timing-based replacement. All three direct controls and the original proposal remain. The public test cohorts have prior project exposure, so this is exploratory follow-up evidence, not an untouched external evaluation.

[Original selection](../experiments/mobile/lowlevel/device-selection.json) · [Prespecified corridor protocol](../experiments/mobile/lowlevel/corridor-protocol.json) · [Bundle build](https://github.com/lab-ambient/kerneloom/actions/runs/47444438202).

## Independent ORT 1.23.2 confirmation: every arm and platform

![All six native confirmation panels with five arms and every timing round](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/assets/lowlevel-native.svg)

Fresh processes and runners use the same frozen portable graphs, ORT 1.23.2 CPU, one thread, five shuffled rounds, 100 warmup and 1,000 measured calls per round, cycling resident validation inputs. Full clean-input validation/test predictions are retained. The four-condition stress filter was measured on the selection host; confirmation does not establish target-device stress robustness. Timing excludes input acquisition, preprocessing and session loading; loading is separately recorded. Across all six panels there are 150,000 measured forward calls and 112,140 labeled input evaluations, not that many independent subjects.

| Platform | Model | Direct FP32 µs | Dynamic INT8 µs | Static QDQ µs | Original layout µs | Corridor µs | Corridor vs FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Linux x86, EPYC 9V45 | HAR CNN/19 | 25.228 | 25.479 | 15.293 | 23.165 | **19.709** | **21.88% lower** |
| Linux x86, EPYC 7763 | DSADS TCN/7 | 154.457 | 155.769 | 100.347 | 156.672 | 147.254 | 4.66% lower |
| Linux ARM64 | HAR CNN/19 | 90.252 | 91.376 | 42.173 | 94.327 | 91.192 | 1.04% higher |
| Linux ARM64 | DSADS TCN/7 | 248.309 | 250.083 | 106.012 | 256.788 | 252.040 | 1.50% higher |
| macOS ARM64 | HAR CNN/19 | 61.334 | 62.104 | 28.125 | 63.917 | 62.250 | 1.49% higher |
| macOS ARM64 | DSADS TCN/7 | 165.730 | 159.813 | 87.542 | 171.500 | 169.646 | 2.36% higher |

The exact ARM CPU model was not recorded by the harness; architecture, OS and available CPU features are in each record. These are native hosted runners, not phone evidence. Build-time host results were stronger for DSADS (123.393→98.144 µs on an Intel Xeon 8370C, 20.46% lower); the independent EPYC 7763 result above is only 4.66%. CPU dependence is part of the result, not a reason to substitute the better number.

## Repository-locked ORT 1.32.0 confirmation

The same frozen five-arm bundles were rerun without model selection or additional optimization on the repository’s current locked ORT version. All six jobs completed; every graph passes full-output parity checks. Each panel has the same five-round protocol and full validation/test coverage as above.

![All six ORT 1.32.0 confirmation panels](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/assets/lowlevel-native-ort132.svg)

| Platform | Model | Direct FP32 µs | Dynamic INT8 µs | Static QDQ µs | Original layout µs | Corridor µs | Corridor vs FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Linux x86, EPYC 9V74 | HAR CNN/19 | 50.015 | 50.425 | 25.117 | 45.058 | **40.902** | **18.22% lower** |
| Linux x86, EPYC 9V74 | DSADS TCN/7 | 125.769 | 126.280 | 53.431 | 117.484 | **110.606** | **12.06% lower** |
| Linux ARM64 | HAR CNN/19 | 91.475 | 92.616 | 43.010 | 96.019 | 92.780 | 1.43% higher |
| Linux ARM64 | DSADS TCN/7 | 251.408 | 252.815 | 108.936 | 257.881 | 254.496 | 1.23% higher |
| macOS ARM64 | HAR CNN/19 | 57.980 | 61.896 | 29.458 | 63.834 | 59.875 | 3.27% higher |
| macOS ARM64 | DSADS TCN/7 | 155.104 | 156.229 | 74.167 | 159.917 | 151.417 | 2.38% lower, timing gate fails |

Corridor versus FP32 passes the full quality-and-separated-timing rule in **2/6 panels** in this version, both x86. DSADS corridor also beats dynamic INT8 by **12.41%**, while increasing test accuracy by 0.2632 percentage points and preserving original FP32 quality. HAR again fails the zero-macro-F1-loss comparison against dynamic INT8; static QDQ is still faster with lower quality.

These runs do not isolate the causal effect of upgrading ORT: hosted CPU models and process conditions differ across runs. Compare arms **within** a panel, not absolute latency between versions. The added experiment shows that the layout benefit can persist with ORT 1.32.0; it does not show that one ORT version is universally faster.

[ORT 1.32.0 raw records](../experiments/mobile/results/lowlevel-native-ort132/) · [Six-job confirmation](https://github.com/lab-ambient/kerneloom/actions/runs/47447725334).

### Full-test quality, identical across all six host platform/version settings

| Model | Arm | Correct / total | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: |
| HAR CNN/19 | Direct FP32 | 2,708 / 2,947 | 91.8901% | 91.9190% |
| HAR CNN/19 | Dynamic INT8 | 2,708 / 2,947 | 91.8901% | 91.9298% |
| HAR CNN/19 | Static QDQ | 2,700 / 2,947 | 91.6186% | 91.6629% |
| HAR CNN/19 | Original layout | 2,708 / 2,947 | 91.8901% | 91.9190% |
| HAR CNN/19 | Corridor | 2,708 / 2,947 | 91.8901% | 91.9190% |
| DSADS TCN/7 | Direct FP32 | 1,862 / 2,280 | 81.6667% | 79.9486% |
| DSADS TCN/7 | Dynamic INT8 | 1,856 / 2,280 | 81.4035% | 79.7259% |
| DSADS TCN/7 | Static QDQ | 1,856 / 2,280 | 81.4035% | 79.6739% |
| DSADS TCN/7 | Original layout | 1,862 / 2,280 | 81.6667% | 79.9486% |
| DSADS TCN/7 | Corridor | 1,862 / 2,280 | 81.6667% | 79.9486% |

The zero-loss audit compares validation and test accuracy, macro F1 and per-class recall against each direct control **and original FP32**. Its timing consistency rule is `min(direct round medians) / max(candidate round medians) > 1.05`. This is descriptive range separation, not a confidence interval or proof of statistical independence.

- In ORT 1.23.2, corridor versus FP32 passes the full rule in **1/6 host model/platform panels**: HAR/x86. Its five medians are 19.719, 19.489, 19.709, 19.850 and 19.519 µs; FP32 is 24.937, 24.927, 25.268, 25.399 and 25.228 µs.
- In ORT 1.23.2, DSADS/x86 passes against dynamic INT8: **5.47% lower latency**, 0.2632 percentage points higher test accuracy, no loss against original FP32. It does **not** meet the >5% range criterion against FP32.
- HAR corridor does not pass the zero-loss comparison against dynamic INT8 because its macro F1 is 0.0108 percentage points lower, despite equal accuracy and lower latency.
- Static QDQ remains faster in every panel. A product allowing its quality loss can reasonably choose that direct recipe.

The older generic compression report contains a file-size-based `strict_exploratory_win` flag. That flag is not the criterion for this algebraic study: use `audit.json`, which tests quality and latency without inferring speed from file size. Layout metadata can slightly increase file bytes.

[All native raw records, summaries and kernel diagnostics](../experiments/mobile/results/lowlevel-native/) · [Independent confirmation workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47445141052).

## Runtime configuration audit

For nine selected pairs, both graphs run the same 18 configurations: 1/2/4 threads × default/no-arena/no-memory-pattern × ordinary `run`/prebound I/O, with spinning disabled. That is **324 configurations**, each with three shuffled 300-call rounds and numerical output checks.

For HAR CNN/19, the ordinary one-thread/default run measured 49.744 µs direct versus 44.987 µs layout. Selecting each arm's best configuration gave 46.890 versus 42.483 µs; both used one thread, disabled arena and prebound I/O. These are screening observations on that host, not the independent confirmation numbers above. Preallocation benefits direct ORT too and is not a Kerneloom-only capability. Multi-thread overhead can dominate small models.

See [ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) and [I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html). No arena toggle is interpreted as measured peak-memory savings.

## Experiment cost and deployment value

The broad six-model screening step took **107 seconds for HAR** and **188 seconds for DSADS** on their hosted x86 workers, including the matched runtime-configuration audit. The complete Actions jobs took 127 and 217 seconds including setup/data preparation/artifact upload. These are timestamp-derived workflow durations; they exclude corridor follow-up, independent confirmations, cloud queueing and device jobs. No retraining or GPU was used. [Source job timestamps](https://github.com/lab-ambient/kerneloom/actions/runs/47442860097).

Per-recipe `build_evaluate_seconds` totals are only partial costs: 44.28 seconds across HAR and 58.48 across DSADS. They exclude base graph transformation/equivalence, timing rounds, runtime sweeps and orchestration; do not present them as total optimization cost. Cloud turnaround is dominated by service scheduling, so it is not a measure of model execution latency.

The x86 ORT 1.32.0 savings are **9.113 µs per CNN forward** and **15.163 µs per TCN forward** under the measured workload. Their value depends on repeated deployment volume and the application's other work. We have not measured an application cost break-even, whole-device energy savings or a proportional throughput increase. Preserve the original model when the target result is inconclusive or slower.

## Qualcomm CPU confirmation

Two five-arm cloud panels are being collected from the frozen corridor bundles: [HAR CNN/19](https://github.com/lab-ambient/kerneloom/actions/runs/47444813064) and [DSADS TCN/7](https://github.com/lab-ambient/kerneloom/actions/runs/47444817969). Each panel budgets 40 jobs: compile, five profiles, complete validation and complete test per arm. Pending jobs are not measured results. This section will be replaced with complete results after collection and offline verification.

## Android packages for the same frozen graphs

[Both packages built successfully](https://github.com/lab-ambient/kerneloom/actions/runs/47448453728). Each APK contains the exact five-arm corridor bundle, verified against the manifest and every ONNX hash. All ten arm executions pass the Android API 35 x86_64 emulator eight-window functional smoke. [Package hashes and exported smoke records](../experiments/mobile/results/layout-android-validation.json) are retained.

The APKs support ARM64 and x86_64 and include model/data assets, so download sizes are approximately 63.9 MB (HAR) and 122.8 MB (DSADS). This is a benchmark harness, not the model footprint or a production application. The physical HONOR Magic V3 has not yet been connected; emulator checks do not establish its full accuracy, sustained performance, energy or battery life.

## Recompute without a cloud account

Install the package from this repository, then:

```sh
uv run python experiments/mobile/verify_lowlevel.py \
  experiments/mobile/results/lowlevel-validation

for bundle in experiments/mobile/results/lowlevel-bundles/*; do
  uv run python experiments/mobile/verify_bundle_evidence.py "$bundle"
done

for panel in experiments/mobile/results/lowlevel-native/* \
             experiments/mobile/results/lowlevel-native-ort132/*; do
  uv run python experiments/mobile/recompute.py "$panel"
done
```

The screening verifier checks archive hashes, confusion-matrix-derived task metrics, raw timings, quality gates, selected candidates and all 324 runtime configurations. The confirmation verifier recomputes summaries and comparison audits from retained predictions and raw timing traces. The `index.json` files contain bundle identity, measured environment and checksums. Kernel diagnostic archives are instrumented evidence, not benchmark samples or portable deployment models.

To repeat the actual measurements, use [lowlevel.yml](https://github.com/lab-ambient/kerneloom/actions/workflows/lowlevel.yml), the frozen bundle workflows, and [lowlevel-confirm.yml](https://github.com/lab-ambient/kerneloom/actions/workflows/lowlevel-confirm.yml). [The device guide](../experiments/mobile/README.md) explains authenticated Qualcomm jobs. Hosted Actions artifacts expire; retained evidence in this repository does not. [Portable graph archives](../experiments/mobile/results/lowlevel-bundles/) preserve all ten standard-ONNX files, frozen manifests, and corridor validation/timing records. They are evidence subsets without source input tensors; reconstruct inputs with `experiments/sequence-models/prepare.py`.

## Remaining limits and useful next steps

The current result supports **target-measured graph selection**, not a default rewrite for ARM devices. The underlying identities and [cross-layer equalization](https://arxiv.org/abs/1906.04721) are established techniques. Kerneloom's contribution here is the guarded transformation pipeline, same-budget controls, kernel-driven follow-up and reproducible accept/reject evidence.

Broader model families, new external cohorts, multiple physical devices per target, power meters, peak-memory measurements and sustained thermal runs remain needed. NPU/compiler paths need their own supported-operator and full-quality comparisons; CPU results cannot stand in for them. Adaptive inference would change the workload and needs a separate sequence-level protocol that counts skipped inference and missed events. No such benefit is claimed by this study.
