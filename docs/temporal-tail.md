# Temporal-tail compute reduction

This experiment tests a narrower proposition than model compression: **can a globally pooled sensor classifier evaluate fewer terminal temporal positions, keep measured accuracy, and execute faster than direct ONNX Runtime?**

The implementation is experimental and opt-in. Temporal subsampling is established practice; this is not a claim of a new quantization algorithm or a general sensor compiler. The approximation does not guarantee accuracy on new inputs.

## Mechanism

`kerneloom.temporal.thin_temporal_tail` recognizes a unique unbranched `Conv1D -> [ReLU] -> ReduceMean(time)` tail. It multiplies the final convolution stride by 2 or 4, retaining positions 0, factor, 2×factor, and so on. Earlier layers, sensor input windows, learned weights, classifier classes and external tensor bindings are preserved. It adds no ONNX operators; actual kernel selection and placement must be inspected on the target backend. It rejects dense temporal outputs, unsupported pooling axes, shared tail branches, ambiguous matches and automatic padding.

For the factor-2 CNN candidates here, terminal positions fall from 32 to 16 and terminal convolution MACs from 884,736 to 442,368. **This halves one convolution, not total model computation.** For DSADS seed 19, total convolution MACs fall from 2,574,576 to 2,132,208 (17.18%); pooling, activations and head operations are excluded from these analytical counts. Parameter count is unchanged. The initial frozen search record calls this static graph-node count `additional_kernel_count`; that historical label is not a measured runtime-kernel count. Current code names it `additional_graph_node_count`. The DSADS seed-19 candidate and its direct dynamic-INT8 control both occupy 268,926 source ONNX bytes. Any target timing improvement between them cannot be attributed to a smaller model file.

```python
from kerneloom.temporal import thin_temporal_tail

metadata = thin_temporal_tail("reference.onnx", "candidate.onnx", factor=2)
# Approximate: evaluate labeled validation data before using the candidate.
```

## Frozen search and validation results

[Protocol](../experiments/mobile/refinement/protocol.json) was committed before the [search run](https://github.com/lab-ambient/kerneloom/actions/runs/47286616975). The 96 candidates are 2 datasets × 2 seeds × 3 temporal factors × 8 direct ORT recipes. All outcomes, per-class metrics, hashes and environments are retained in the [compressed raw records](../experiments/mobile/results/temporal-validation/index.json).

No retraining is performed. Calibration uses 64 windows, with a fixed seed. Search reads calibration and validation inputs and validation labels; it does not evaluate test predictions. Each recipe is screened on clean validation data, additive noise (σ=0.03), gain 1.05, and first-channel mean imputation. Eligibility requires accuracy ≥75%, zero observed accuracy or macro-F1 degradation, and at most 5 percentage points of per-class recall degradation against FP32. A temporal candidate must additionally pass against the selected direct recipe across all four conditions. These are finite-dataset gates, not guarantees of population-level non-inferiority.

The controls include FP32, dynamic INT8, narrow Conv/MatMul/Gemm QDQ, all-supported-operator QDQ, U8S8/S8S8/U8U8 variants, and entropy/percentile calibration. Timing is three shuffled single-thread host rounds, 50 warmups and 300 calls per round. It is only a screening measurement.

| Dataset / checkpoint | Selected direct | Selected temporal | Direct clean val accuracy | Temporal clean val accuracy | Host direct µs | Host temporal µs | Host latency reduction |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| uci-har / cnn-seed-7 | No eligible baseline | None | — | — | — | — | No claim |
| uci-har / cnn-seed-19 | factor-1-fp32 | factor-2-fp32 | 91.8846% | 91.8846% | 33.6565 | 30.3060 | 9.95% |
| dsads / cnn-seed-7 | factor-1-fp32 | factor-2-dynamic_int8 | 82.4561% | 82.8070% | 36.2040 | 33.6360 | 7.09% |
| dsads / cnn-seed-19 | factor-1-fp32 | factor-2-dynamic_int8 | 89.8246% | 89.9123% | 36.1040 | 32.9900 | 8.63% |

UCI HAR seed 7 has no eligible baseline because even FP32 falls below 75% accuracy under the missing-channel condition. This failure remains visible; the threshold was not relaxed. Direct static QDQ can be faster and have higher clean accuracy while failing another validation condition. Such controls remain in the device comparison; “excluded by the stress gate” does not mean “slower than Kerneloom.”

## Target-device confirmation

[Frozen packages](https://github.com/lab-ambient/kerneloom/actions/runs/47287403083) retain exact selected graph hashes, the full search record, all validation/test windows and explicit direct controls. Packaging computes host expected outputs only after the candidate is frozen. The first target panel is [DSADS CNN seed 19](https://github.com/lab-ambient/kerneloom/actions/runs/47287639063), selected for promising validation quality and speed, not after examining device test results.

Four arms run on Qualcomm-hosted Samsung Galaxy S24 (Family), CPU: original FP32, direct dynamic INT8, direct static QDQ and factor-2 temporal thinning + dynamic INT8. Each receives one compile job, five profile jobs with the same input window, all 1,140 validation windows and all 2,280 test windows. Upload coalescing changes job boundaries only; model batch size remains one.

The other two validation-selected candidates also completed measurement: [UCI HAR CNN seed 19](https://github.com/lab-ambient/kerneloom/actions/runs/47289130584) and [DSADS CNN seed 7](https://github.com/lab-ambient/kerneloom/actions/runs/47289135435). This covers all three eligible checkpoints from the frozen search; UCI HAR seed 7 remains an ineligible outcome. No new candidate was chosen using test results.

After freezing the DSADS seed-19 candidate, its host expected test accuracy was 77.9386%, compared with 78.1140% for direct dynamic INT8. That fails the zero-loss test gate on the host. The complete device test reproduced that accuracy loss; host validation success was insufficient.

The supplemental `audit_temporal.py` compares the frozen candidate against **every** direct control, including controls that failed a host stress gate. It reports validation/test quality deltas and all five raw-trace job medians. Its descriptive speed flag requires both quality gates and a fastest-direct / slowest-candidate job-median ratio greater than 1.05. It does not pair unrelated jobs, require smaller files, infer significance from individual timing samples, or silently substitute a different candidate after a test failure.

**All three target panels completed: 0/3 passed the combined zero-observed-quality-loss and separated-timing gate.** [Full tables, all repetitions, task scores, audit comparisons and raw evidence](qualcomm-results.md) are published together.

| Checkpoint | Direct FP32 raw median | Temporal raw median | Test accuracy change vs FP32 | Test macro-F1 change vs FP32 | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| UCI HAR seed 19 | 63 µs | 47 µs | −0.1018 pp | −0.0972 pp | Faster aggregate, quality fails |
| DSADS seed 7 | 62 µs | 58 µs | 0 pp | −0.0375 pp | Same accuracy, macro-F1 fails |
| DSADS seed 19 | 62 µs | 78 µs | −0.1316 pp | −0.1405 pp | Quality and primary timing fail |

Direct dynamic INT8 and static QDQ are also retained in every panel. Direct static QDQ is faster than the temporal candidate in all three. Against direct dynamic INT8, the DSADS seed-7 candidate has higher test accuracy and 23.68% lower aggregate latency, but slightly lower validation macro F1 and overlapping timing ranges. It therefore still fails the frozen combined criterion. Supplementary labeled-job timing supports some directional speedups but cannot replace the primary protocol or rescue test-quality failures.

**Deployment decision:** keep temporal thinning experimental and opt-in. Do not promote these candidates as accuracy-preserving defaults, relax the gates after seeing test results, or reselect using test labels. Reducing operations can improve measured inference latency, but this batch did not establish a robust zero-quality-loss deployment advantage.

The next optimization hypothesis is selective, target-measured rewriting: retain sensitive temporal positions/layers, constrain added operator boundaries, and compare every proposal with strong direct QDQ controls. It requires a new validation protocol and independent confirmation; it is not a demonstrated result from this study. Fixed-device shuffled native trials are needed to separate graph effects from service scheduling variance. Vendor-managed runtime versions and scheduling differ from the pinned-ORT Android harness. No energy, battery, end-to-end or worst-case bound is inferred from these jobs.

## Reproduce

1. Run `temporal-refinement.yml` against the frozen mobile source workflow to reproduce validation-only screening.
2. Run `temporal-bundle.yml` with the source and search run IDs to freeze the selected graphs and build complete device bundles.
3. Run `qualcomm.yml` with `bundle_run_id=47287403083`, `bundle_artifact=refined-dsads-cnn-seed-19`, `dataset=dsads`, `model=cnn-seed-19`, `backend=onnx_cpu`, `device=Samsung Galaxy S24 (Family)`, `chunk_size=10000`, and a 32-job cap. The repository secret `QAI_HUB_API_TOKEN` is required only for submission.
4. Download `qualcomm-state` and the matching bundle. Recompute with `PYTHONPATH=src python experiments/mobile/report.py --bundle PATH_TO_BUNDLE --cloud PATH_TO_STATE --out NEW_REPORT_DIRECTORY`.

The dataset subjects are public and have appeared in earlier project experiments. This is exploratory evidence, not a previously untouched external cohort. Additional checkpoints, model families, devices and independent held-out studies remain necessary before a general performance claim.


Published full-panel records can be checked offline with `uv run python experiments/mobile/recompute.py experiments/mobile/results/qualcomm-full/PANEL`. This verifies archive checksums and recomputes every task score, timing statistic and temporal comparison from the archived manifest and collected predictions/profiles. No Qualcomm credentials or model execution are needed for this numerical audit. Running fresh hardware measurements still requires the original bundle and service access.
