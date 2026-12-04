# Qualcomm real-device results

**Completed panel: 48/48 cloud jobs, six executed graphs, one retained build failure.** The first full panel establishes a measured trade-off, not general superiority over ONNX Runtime. Three additional temporal-compute panels are still running and are reported separately below.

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

## Temporal compute reduction: full panels pending

The [frozen validation experiment](temporal-tail.md) halves the terminal convolution's positions without reducing parameter count. All three eligible checkpoints are now undergoing full CPU comparisons:

| Dataset / checkpoint | Run | Planned service jobs | State |
| --- | --- | ---: | --- |
| UCI HAR / CNN seed 19 | [Run](https://github.com/lab-ambient/kerneloom/actions/runs/47289130584) | 32 | Running |
| DSADS / CNN seed 7 | [Run](https://github.com/lab-ambient/kerneloom/actions/runs/47289135435) | 32 | Running |
| DSADS / CNN seed 19 | [Run](https://github.com/lab-ambient/kerneloom/actions/runs/47287639063) | 32 | Running |

Each candidate was selected using validation data and frozen before test evaluation. All direct controls remain visible. Pending results are not counted as wins.

## Recompute and inspect

```sh
uv run python experiments/mobile/recompute.py experiments/mobile/results/qualcomm-full/original-har7
```

This verifies file checksums and recomputes the published task scores and timing summary from the archived manifest, predictions and raw profiles. The `cloud-state.tar.gz` archive also preserves the immutable job plan, job IDs, compiled graphs, raw output tensors and original profiles. Fresh service measurements need the matching input bundle and a Qualcomm account; numerical report verification does not.
