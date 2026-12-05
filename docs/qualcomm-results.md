# Qualcomm real-device results

A separate [layout and kernel-fusion follow-up](lowlevel-results.md#qualcomm-cpu-confirmation) adds 80 completed cloud jobs and preserves all outcomes. It does not establish consistent phone acceleration. The four panels below remain the earlier low-rank/temporal study.

**Complete: 144/144 unique cloud jobs, 18 executed graphs, 90 primary profiles and 67,920 labeled input evaluations.** All four frozen panels completed. The study establishes a narrow measured trade-off, not general superiority over ONNX Runtime. **None of the three new temporal candidates passed the combined zero-observed-quality-loss and separated-timing gate.** Direct static QDQ has the lowest primary median in every panel. [Aggregate evidence index](../experiments/mobile/results/qualcomm-full/index.json).

The original low-rank panel has a useful scoped result: weighted FP32 and direct dynamic INT8 share 91.5847% test accuracy, with 40 versus 54 µs raw median latency. Their timing ranges overlap. The new temporal experiment reduces actual convolution work without reducing parameter count, but its test-quality and timing results do not justify an accuracy-preserving default.

[Completed workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47286680260) · [Raw evidence and checksums](../experiments/mobile/results/qualcomm-full/original-har7/index.json) · [Frozen protocol and harness](../experiments/mobile/README.md)

## UCI HAR CNN seed 7: structural compression

Samsung Galaxy S24 (Family), Snapdragon 8 Gen 3, Android 14, Qualcomm-hosted CPU execution. Every reported layer in all 30 profiles used CPU. This is not an HONOR Magic V3 or NPU measurement. Qualcomm manages the deployed runtime; it must not be assumed to be the pinned host ORT version. All arms use the same requested CPU options and service defaults. Cloud thread count, device clocks and a single physical handset were not pinned by this protocol.

Each of the six executable arms has one compile job, five profiling jobs, all **1,109 validation windows** and all **2,947 test windows**. Each profiling job reports 100 raw inference samples; all 3,000 samples are retained. Profiling uses the same first validation window. Upload grouping was coalesced without changing input windows or batch-one graph shapes. The archived migration record preserves the original plan hash and reused job IDs.

| Recipe | Val accuracy | Test accuracy | Test macro F1 | Raw trace median µs | Raw trace p95 µs | Vendor estimate µs | Compiled bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 88.7286% | 91.7204% | 91.7933% | 54 | 89.20 | 52 | 203,675 |
| `direct_dynamic_int8` | 88.7286% | 91.5847% | 91.6527% | 54 | 93.50 | 53 | 202,437 |
| `direct_static_qdq` | 88.4581% | 91.4150% | 91.4958% | 33 | 56.05 | 31 | 51,794 |
| `svd_fp32` | Build failure | — | — | — | — | — | — |
| `weighted_fp32` | 89.1794% | 91.5847% | 91.6578% | 40 | 68.35 | 39 | 90,880 |
| `weighted_dynamic_int8` | 89.2696% | 91.5507% | 91.6191% | 44 | 64.20 | 41 | 89,652 |
| `weighted_static_qdq` | 88.9991% | 91.3132% | 91.3920% | 46 | 72.35 | 37 | 26,484 |

“Raw trace median” is the median of five per-job medians. “Raw trace p95” is the median of five per-job p95 values. All service-reported samples, including initial calls, are included. Vendor estimates are a separate median of the five `estimated_inference_time` fields. These are not independently measured application end-to-end timings or worst-case bounds. In all 30 profiles of this completed panel, the vendor estimate equals the minimum value in the raw trace; it is not the trace median. [Qualcomm describes these measurements as inference-framework microbenchmarks](https://workbench.aihub.qualcomm.com/docs/hub/how-inference-jobs-work.html), with per-layer instrumentation in a separate pass. We preserve both the minimum-based estimates and the full-trace statistics rather than treating them as interchangeable.

![Six recipes by test accuracy and inference latency; weighted FP32 adds a middle trade-off point, while direct QDQ is fastest. Horizontal lines show the observed timing range.](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/docs/assets/qualcomm-har-tradeoff.svg)

### What improved

Weighted low-rank FP32 and direct dynamic INT8 both classify **2,699/2,947** test windows correctly (**91.5847%**). Weighted FP32 has slightly higher macro F1 (91.6578% versus 91.6527%). Its aggregate raw trace median is **40 versus 54 µs: 25.93% lower latency**, or 1.35× the inverse-latency ratio. Vendor medians also favor it, 39 versus 53 µs. Test recall's largest class-level decrease against that direct control is 0.202 percentage points.

This produces an additional empirical accuracy/latency trade-off point: lower measured median latency than direct FP32/dynamic INT8, higher accuracy than direct static QDQ. The weighted graph reduces analytically counted convolution MACs from 1,815,552 to 824,832 (54.57%), while increasing the convolution count from three to six. These counts exclude pooling, activations and head operations. This is a compute-graph change, not merely smaller weight storage; the additional kernel boundaries help explain why a large MAC reduction need not beat direct static QDQ. Direct dynamic INT8 quantizes supported MatMul/Gemm operations in this CPU recipe; the convolutions remain floating point, so it must not be described as a fully INT8 CNN.

### What did not improve

**Direct static QDQ is fastest**: 33 µs raw median versus 40 µs for weighted FP32. Weighted FP32 is 21.21% slower than that control, while test accuracy is 0.1697 percentage points higher. Against original FP32, weighted FP32 loses 0.1357 percentage points of test accuracy (four windows). Therefore it is not a zero-loss replacement for the FP32 reference and does not beat every direct ORT recipe.

The original protocol permits up to one percentage point of accuracy and macro-F1 loss relative to FP32. Under those predeclared tolerances, the selector correctly chooses **direct static QDQ**, and the Kerneloom structural candidates do not win. The new temporal experiment uses a stricter zero-observed-loss gate; the two standards must not be conflated.

### Variability and portability

The five raw job medians (µs) are:

- `fp32`: 54, 52, 51, 67, 75.
- `direct_dynamic_int8`: 54, 90, 54, 48, 47.
- `direct_static_qdq`: 33, 62, 29, 56, 32.
- `weighted_fp32`: 39, 56, 37, 40, 68.
- `weighted_dynamic_int8`: 42, 41, 44, 49, 44.
- `weighted_static_qdq`: 55, 40, 46, 41, 60.

The ranges overlap substantially. The 25.93% aggregate improvement is descriptive evidence from this panel, **not a statistically established or consistently separated repeated-job speedup**. The jobs are not paired independent controlled-device trials. A fixed-device interleaved native benchmark is still needed to assess repeatability under controlled clocks, thermals and load.

Weighted FP32 matches the host output tolerance on every evaluated output element. Weighted static QDQ differs from host expected outputs in 7,519 test logit elements; its measured cloud task accuracy is retained, but numerical portability is not established. This is another reason to inspect target outputs rather than assume a host-quantized graph transfers unchanged.

No measured energy, battery life, steady-state thermal result or end-to-end pipeline benefit is claimed. Compiled bytes are file size, not peak RAM.

## Supplementary timing from the existing labeled jobs

The [read-only collection workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47299726123) downloaded time statistics from the twelve already completed validation/test jobs. **No new hardware jobs were submitted.** These jobs used `profile=False`; [the SDK still returns inference-time statistics while omitting the extra per-layer profiling pass](https://workbench.aihub.qualcomm.com/docs/hub/faq.html#what-is-the-difference-between-profile-true-and-profile-false-in-submit-inference-job). They supplied the full labeled splits, and returned 1,109 timing samples for each validation job and 2,947 for each test job. We do not assume a timing-to-label row mapping.

| Recipe | Validation-job median µs | Test-job median µs | Test-job p95 µs |
| --- | ---: | ---: | ---: |
| `fp32` | 51 | 52 | 59 |
| `direct_dynamic_int8` | 54 | 64 | 71 |
| `direct_static_qdq` | 29 | 29 | 34 |
| `weighted_fp32` | 39 | 41 | 55 |
| `weighted_dynamic_int8` | 40 | 41 | 45 |
| `weighted_static_qdq` | 40 | 42 | 51 |

These supplementary observations also favor weighted FP32 over direct dynamic INT8: 54→39 µs in the validation job (27.78% lower) and 64→41 µs in the test job (35.94% lower), with the same measured test accuracy. Direct static QDQ remains faster at 29 µs and has the lower accuracy reported above. This is supporting evidence from one validation and one test job per arm, not a replacement for the primary five-profile comparison, a new recipe selection, or an independent paired experiment.

The full supplementary traces and their provenance are archived in `quality-profiles.json.gz`. The offline recomputation command verifies their raw checksums and recomputes the summary statistics, too.

## Temporal compute reduction: complete device panels

All three validation-selected candidates completed full cloud CPU evaluation. Each panel contains four arms and 32 service jobs: one compilation, five profiling jobs and two full labeled inference jobs per arm. These candidates were frozen before test evaluation; none was replaced using test outcomes. The [method and validation search](temporal-tail.md) remain opt-in research.

![All four panels showing every raw profiling repetition and test accuracy changes.](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/docs/assets/qualcomm-comparison.svg)

### UCI HAR / CNN seed 19

[Completed workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47289130584) · [Raw evidence and checksums](../experiments/mobile/results/qualcomm-full/temporal-har19/index.json)

| Recipe | Val accuracy | Test accuracy | Test macro F1 | Raw median µs | Raw p95 µs | Vendor estimate µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 91.8846% | 91.8901% | 91.9190% | 63 | 121.25 | 52 |
| `direct_dynamic_int8` | 91.8846% | 91.8901% | 91.9298% | 53 | 140.55 | 52 |
| `direct_static_qdq` | 92.0649% | 91.7543% | 91.7995% | 33 | 55 | 32 |
| `temporal_candidate` | 91.8846% | 91.7883% | 91.8218% | 47 | 76.15 | 43 |

Five raw job medians (µs), with no repeats removed:

- `fp32`: 52, 62.5, 80, 63, 84.
- `direct_dynamic_int8`: 52, 88, 59, 53, 52.
- `direct_static_qdq`: 32, 35, 33, 33, 38.
- `temporal_candidate`: 42, 43, 49, 47, 60.

Supplementary time statistics from the already completed labeled jobs:

| Recipe | Validation-job median µs | Test-job median µs | Test-job p95 µs |
| --- | ---: | ---: | ---: |
| `fp32` | 50 | 60 | 72 |
| `direct_dynamic_int8` | 50 | 52 | 69 |
| `direct_static_qdq` | 33 | 32 | 38 |
| `temporal_candidate` | 42 | 42 | 46 |

[Read-only supplementary collection](https://github.com/lab-ambient/kerneloom/actions/runs/47307006144) submitted no new hardware jobs. These single-job observations do not replace the five-profile primary comparison.

### DSADS / CNN seed 7

[Completed workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47289135435) · [Raw evidence and checksums](../experiments/mobile/results/qualcomm-full/temporal-dsads7/index.json)

| Recipe | Val accuracy | Test accuracy | Test macro F1 | Raw median µs | Raw p95 µs | Vendor estimate µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 82.4561% | 81.0088% | 79.2957% | 62 | 110.5 | 61 |
| `direct_dynamic_int8` | 82.8070% | 80.9649% | 79.2211% | 76 | 114.15 | 64 |
| `direct_static_qdq` | 82.8070% | 80.9649% | 79.2645% | 43 | 79.05 | 38 |
| `temporal_candidate` | 82.8070% | 81.0088% | 79.2582% | 58 | 101.2 | 56 |

Five raw job medians (µs), with no repeats removed:

- `fp32`: 62, 69, 61, 86, 62.
- `direct_dynamic_int8`: 82, 81, 76, 60, 75.
- `direct_static_qdq`: 39, 44, 40, 43, 65.
- `temporal_candidate`: 53, 62, 59, 54, 58.

Supplementary time statistics from the already completed labeled jobs:

| Recipe | Validation-job median µs | Test-job median µs | Test-job p95 µs |
| --- | ---: | ---: | ---: |
| `fp32` | 60 | 64 | 74 |
| `direct_dynamic_int8` | 61 | 61 | 89 |
| `direct_static_qdq` | 39 | 39 | 44 |
| `temporal_candidate` | 54 | 57 | 84 |

[Read-only supplementary collection](https://github.com/lab-ambient/kerneloom/actions/runs/47307622453) submitted no new hardware jobs. These single-job observations do not replace the five-profile primary comparison.

### DSADS / CNN seed 19

[Completed workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47287639063) · [Raw evidence and checksums](../experiments/mobile/results/qualcomm-full/temporal-dsads19/index.json)

| Recipe | Val accuracy | Test accuracy | Test macro F1 | Raw median µs | Raw p95 µs | Vendor estimate µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 89.8246% | 78.0702% | 76.1871% | 62 | 180.25 | 61 |
| `direct_dynamic_int8` | 89.9123% | 78.1140% | 76.2336% | 74 | 185.15 | 61 |
| `direct_static_qdq` | 89.2982% | 78.3772% | 76.4344% | 39.5 | 81.3 | 37 |
| `temporal_candidate` | 89.9123% | 77.9386% | 76.0465% | 78 | 130.3 | 59 |

Five raw job medians (µs), with no repeats removed:

- `fp32`: 61.5, 60, 62, 63, 73.
- `direct_dynamic_int8`: 74, 63, 111, 60, 111.
- `direct_static_qdq`: 40, 39, 36, 43, 39.5.
- `temporal_candidate`: 61, 56, 78, 91, 102.

Supplementary time statistics from the already completed labeled jobs:

| Recipe | Validation-job median µs | Test-job median µs | Test-job p95 µs |
| --- | ---: | ---: | ---: |
| `fp32` | 55 | 55 | 62 |
| `direct_dynamic_int8` | 62 | 62 | 70 |
| `direct_static_qdq` | 37 | 39 | 47 |
| `temporal_candidate` | 50 | 53 | 60 |

[Read-only supplementary collection](https://github.com/lab-ambient/kerneloom/actions/runs/47304670909) submitted no new hardware jobs. These single-job observations do not replace the five-profile primary comparison.

### Frozen-gate audit

Positive latency reduction means faster; negative means slower. Quality requires zero observed accuracy and macro-F1 loss, accuracy at least 75%, and no class recall loss above five percentage points. The descriptive speed flag also requires the fastest direct-control job median divided by the slowest candidate job median to exceed 1.05. It is not a statistical confidence interval.

| Candidate checkpoint | Direct control | Test accuracy delta pp | Test macro-F1 delta pp | Primary latency reduction | Validation / test quality | Quality + separated speed |
| --- | --- | ---: | ---: | ---: | --- | --- |
| UCI HAR / CNN seed 19 | `fp32` | -0.1018 | -0.0972 | +25.40% | Pass / Fail | No |
| UCI HAR / CNN seed 19 | `direct_dynamic_int8` | -0.1018 | -0.1080 | +11.32% | Pass / Fail | No |
| UCI HAR / CNN seed 19 | `direct_static_qdq` | +0.0339 | +0.0224 | -42.42% | Fail / Pass | No |
| DSADS / CNN seed 7 | `fp32` | +0.0000 | -0.0375 | +6.45% | Pass / Fail | No |
| DSADS / CNN seed 7 | `direct_dynamic_int8` | +0.0439 | +0.0371 | +23.68% | Fail / Pass | No |
| DSADS / CNN seed 7 | `direct_static_qdq` | +0.0439 | -0.0063 | -34.88% | Fail / Fail | No |
| DSADS / CNN seed 19 | `fp32` | -0.1316 | -0.1405 | -25.81% | Pass / Fail | No |
| DSADS / CNN seed 19 | `direct_dynamic_int8` | -0.1754 | -0.1871 | -5.41% | Pass / Fail | No |
| DSADS / CNN seed 19 | `direct_static_qdq` | -0.4386 | -0.3879 | -97.47% | Pass / Fail | No |

## Optimization decision

Keep structural compression and temporal thinning validation-gated and opt-in. The current data do not justify an automatic claim that Kerneloom beats a well-chosen direct ORT recipe. If the deployment can accept the declared quality loss, direct static QDQ is a strong baseline; if it cannot, retain the quality-feasible reference instead of silently lowering the threshold.

The temporal results explain why two separate checks matter. UCI HAR seed 19 achieves 25.40% lower aggregate latency than FP32 but loses three correct test predictions. DSADS seed 7 keeps the same number of correct predictions, with 6.45% lower aggregate latency, but loses 0.0375 percentage points of macro F1. DSADS seed 19 loses quality and its primary median is 25.81% slower than FP32, even though the supplementary labeled-job timing is more favorable. Neither selecting the best timing source nor weakening the quality gate after the fact would establish the requested advantage.

This study covers small CNN classifiers from two public datasets, with checkpoints already used in earlier project work. It does not establish behavior for large sensor encoders, attention models, unseen cohorts, NPU execution or other devices. The next optimization hypothesis is hardware-measured selective rewriting with operator-boundary costs and quality-sensitive layers retained, followed by fixed-device interleaved confirmation. That remains future research, not a proven capability.

Three [frozen-candidate Android APKs](../experiments/mobile/results/temporal-android/index.json) have passed build, lint, embedded-manifest verification and all twelve native emulator smoke arms. They are ready for the later HONOR Magic V3 run; emulator results are not physical-phone performance evidence.

## Recompute and inspect

```sh
for panel in original-har7 temporal-har19 temporal-dsads7 temporal-dsads19; do
  uv run python experiments/mobile/recompute.py "experiments/mobile/results/qualcomm-full/$panel"
done
```

This verifies file checksums and recomputes the published task scores and timing summary from the archived manifest, predictions and raw profiles. The `cloud-state.tar.gz` archive also preserves the immutable job plan, job IDs, compiled graphs, raw output tensors and original profiles. Fresh service measurements need the matching input bundle and a Qualcomm account; numerical report verification does not.
