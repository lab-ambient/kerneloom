# Explicit backend and transfer-boundary results

## Independent CPU repeat with recorded processor identity

[Workflow 47482755478](https://github.com/lab-ambient/kerneloom/actions/runs/47482755478) repeats the same frozen graph pairs, all three direct controls, both timing paths and all original validation/test inputs. It records CPU identity and ISA flags. This is independent timing replication on fresh workers, not a new dataset or cohort. Each run retains the same five-round, 100-warmup, 1,000-call protocol.

- **HAR CNN/19:** AMD EPYC 7763 64-Core Processor.
- **DSADS TCN/7:** INTEL(R) XEON(R) PLATINUM 8573C.

| Model | Direct control | Path | Direct µs | Corridor µs | Latency reduction | Zero observed task loss | Full rule |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| HAR CNN/19 | fp32 | host | 65.017 | 62.572 | +3.76% | PASS | FAIL |
| HAR CNN/19 | fp32 | bound | 60.633 | 57.778 | +4.71% | PASS | FAIL |
| HAR CNN/19 | direct_dynamic_int8 | host | 66.033 | 62.377 | +5.54% | FAIL | FAIL |
| HAR CNN/19 | direct_dynamic_int8 | bound | 61.515 | 57.417 | +6.66% | FAIL | FAIL |
| HAR CNN/19 | direct_static_qdq | host | 47.239 | 62.226 | -31.73% | PASS | FAIL |
| HAR CNN/19 | direct_static_qdq | bound | 42.198 | 57.387 | -35.99% | PASS | FAIL |
| DSADS TCN/7 | fp32 | host | 111.050 | 91.423 | +17.67% | PASS | PASS |
| DSADS TCN/7 | fp32 | bound | 108.272 | 88.817 | +17.97% | PASS | PASS |
| DSADS TCN/7 | direct_dynamic_int8 | host | 110.701 | 91.552 | +17.30% | PASS | PASS |
| DSADS TCN/7 | direct_dynamic_int8 | bound | 108.198 | 88.978 | +17.76% | PASS | PASS |
| DSADS TCN/7 | direct_static_qdq | host | 54.465 | 91.710 | -68.38% | FAIL | FAIL |
| DSADS TCN/7 | direct_static_qdq | bound | 52.171 | 89.418 | -71.40% | FAIL | FAIL |

**4/12 comparisons pass the full rule in this repeat:** DSADS against FP32 and dynamic INT8, through both paths. On Xeon 8573C, DSADS host latency falls from 111.0505 to 91.423 µs (**17.67%**) with unchanged observed FP32 accuracy/macro F1. On EPYC 7763, HAR improves only 3.76% in the host path and does not pass the timing gate. Static QDQ remains faster in both models.

This repeat does not support carrying the initial HAR 28% result across arbitrary x86 workers. The two models ran on different CPU types, and the original run did not record its CPU model; the change in benefit cannot be attributed causally to a particular instruction set. All measured outcomes remain public.

![All controls in the named-CPU repeat, including the HAR failure and faster static-QDQ controls](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/assets/backend-cpu-repeat.svg)

[Retained repeat outputs, timings, profiles and processor metadata](../experiments/mobile/results/backend-host-repeat/) can be verified with `uv run python experiments/mobile/verify_backends.py <panel-folder>`.

## Initial hosted CPU confirmation (processor identity not recorded)

[Workflow 47473790330](https://github.com/lab-ambient/kerneloom/actions/runs/47473790330) completed both frozen-model panels on Linux x86_64 with ORT 1.32.0. It confirms the same corridor candidates against **all three direct controls**, each with identical options, through both ordinary host calls and preallocated bound calls. This is CPU evidence, not a CUDA or NPU benchmark. The exact CPU model was not recorded in this run, so absolute timing cannot be attributed to a named processor or compared causally with the earlier EPYC runs.

Both original validation and test splits are evaluated, retaining split-specific accuracy and macro F1: 4,056 HAR windows and 3,420 DSADS windows. The experiment retains **120,000 timed calls**, **89,712 backend quality evaluations**, and 22,428 additional CPU-reference output evaluations. Graphs are frozen before this run; no outcome reselects a candidate. Every pair has five randomized-order rounds, 100 warmups and 1,000 calls per arm/path/round, cycling through all supplied inputs.

`host` includes the ORT call and output allocation; `bound` uses preallocated I/O and excludes explicit input-buffer updates and host output copies. Both exclude feed validation, loading, acquisition and preprocessing. Bound timing is not application latency. The direct graph receives the same buffer optimization, so a gain does not come from withholding it from the baseline.

| Model | Direct control | Path | Direct µs | Corridor µs | Latency reduction | Zero observed task loss | Full rule |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| HAR CNN/19 | fp32 | host | 34.886 | 25.118 | 28.00% | PASS | PASS |
| HAR CNN/19 | fp32 | bound | 33.380 | 22.966 | 31.20% | PASS | PASS |
| HAR CNN/19 | direct_dynamic_int8 | host | 35.837 | 24.668 | 31.17% | FAIL | FAIL |
| HAR CNN/19 | direct_dynamic_int8 | bound | 34.280 | 22.982 | 32.96% | FAIL | FAIL |
| HAR CNN/19 | direct_static_qdq | host | 20.953 | 24.847 | -18.58% | PASS | FAIL |
| HAR CNN/19 | direct_static_qdq | bound | 19.332 | 23.460 | -21.35% | PASS | FAIL |
| DSADS TCN/7 | fp32 | host | 159.288 | 142.006 | 10.85% | PASS | PASS |
| DSADS TCN/7 | fp32 | bound | 153.612 | 136.455 | 11.17% | PASS | PASS |
| DSADS TCN/7 | direct_dynamic_int8 | host | 160.475 | 141.580 | 11.77% | PASS | PASS |
| DSADS TCN/7 | direct_dynamic_int8 | bound | 154.779 | 135.869 | 12.22% | PASS | PASS |
| DSADS TCN/7 | direct_static_qdq | host | 105.027 | 141.340 | -34.57% | FAIL | FAIL |
| DSADS TCN/7 | direct_static_qdq | bound | 99.100 | 135.788 | -37.02% | FAIL | FAIL |

![All twelve CPU comparisons, including every quality and timing failure](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/assets/backend-cpu.svg)

Both models pass against FP32 in both paths. DSADS also passes against dynamic INT8. HAR has lower test macro F1 than the dynamic control; DSADS has lower validation macro F1 than static QDQ. Static QDQ is faster in both models. These failures remain failures even when another metric improves. Different direct-comparator pairs are independent runs, so the repeated candidate timings need not be identical.

The full rule requires zero accuracy/macro-F1 loss overall and in each split, relative to both the matching direct graph and its CPU execution, plus `min(direct round medians) / max(candidate round medians) > 1.05`. This is a descriptive separation gate, not statistical independence or a confidence bound. Compare every direct control; these results do not establish superiority over an allowed-loss static-QDQ deployment.

[Complete retained host evidence](../experiments/mobile/results/backend-host/) includes raw output arrays, raw timings, placement profiles, all comparator outcomes and input metadata. Source input arrays are omitted; reconstruct them from the pinned bundle workflow recorded in the protocol. File hashes and all derived values can be checked without a device or credentials:

```sh
for panel in experiments/mobile/results/backend-host/*; do
  uv run python experiments/mobile/verify_backends.py "$panel"
done
```

The verifier recomputes task scores, condition gates, timing summaries and full-rule decisions. Output arrays and archives must match exact hashes. Numerical fidelity reductions allow only tiny cross-platform floating-point roundoff (`rtol=1e-10`, `atol=1e-12`); task decisions are unchanged.

## NVIDIA validation boundary

The CUDA/CUDA Graph/TensorRT runner, strict provider checks, full-quality comparator and manually dispatched NVIDIA workflow are implemented. **No NVIDIA GPU measurements have been completed.** CPU tests and CUDA option tests are not GPU correctness or performance validation. The repository has no NVIDIA self-hosted runner at the time of this study.

[The isolated GPU-wheel CI check](https://github.com/lab-ambient/kerneloom/actions/runs/47475025368) installed `onnxruntime-gpu==1.32.0` without the CPU distribution. The runtime registered CUDA and TensorRT providers, but actual accelerator initialization was unusable on the CPU worker. All three requested configurations were explicitly rejected, with no timing or speed comparison emitted. This tests packaging and fallback rejection, not GPU execution. It demonstrates why listing an available provider is insufficient proof of hardware acceleration.

## Complete Snapdragon NPU confirmation

The primary experiment completed **80 cloud jobs**: ten compilations, fifty profile jobs and twenty full-split quality jobs. It reuses the same ten frozen source graphs (two models × five arms) and all **37,380 labeled input evaluations** on the Samsung Galaxy S24 family, Android 14, Snapdragon 8 Gen 3. The authenticated collector uses `qai-hub==0.59.0`. Watch-window timeouts were resumed using the existing journal; completed or pending jobs were not resubmitted.

All source recipes use the same requested ONNX/NPU backend. Source names such as FP32 and INT8 identify the submitted ONNX recipe, **not a verified physical arithmetic mode**: the cloud service defaults can enable HTP FP16. Each profile retains actual compute-unit entries; static QDQ can use mixed CPU/NPU execution. These vendor compilation and execution options are available to direct ORT too.

| Model | Source recipe | Median µs | Five-job range µs | Test accuracy | Test macro F1 | Original CPU FP32 gates (val/test) | Placement in every profile |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| HAR CNN/19 | fp32 | 78.00 | 70.00–101.00 | 91.8901% | 91.9190% | PASS/PASS | NPU only |
| HAR CNN/19 | direct_dynamic_int8 | 76.00 | 69.00–119.50 | 91.8561% | 91.8924% | PASS/FAIL | NPU only |
| HAR CNN/19 | direct_static_qdq | 92.50 | 72.50–102.50 | 91.6865% | 91.7346% | FAIL/FAIL | Mixed CPU/NPU |
| HAR CNN/19 | rewrite_candidate | 71.00 | 70.00–76.00 | 91.8901% | 91.9190% | PASS/PASS | NPU only |
| HAR CNN/19 | rewrite_corridor | 76.00 | 72.00–128.00 | 91.8901% | 91.9190% | PASS/PASS | NPU only |
| DSADS TCN/7 | fp32 | 87.00 | 81.00–88.00 | 81.7105% | 80.0283% | PASS/PASS | NPU only |
| DSADS TCN/7 | direct_dynamic_int8 | 85.00 | 81.00–110.50 | 81.5351% | 79.9038% | FAIL/FAIL | NPU only |
| DSADS TCN/7 | direct_static_qdq | 72.00 | 70.00–128.00 | 81.4474% | 79.7417% | FAIL/FAIL | Mixed CPU/NPU |
| DSADS TCN/7 | rewrite_candidate | 117.00 | 83.00–139.00 | 81.7105% | 80.0247% | PASS/PASS | NPU only |
| DSADS TCN/7 | rewrite_corridor | 89.00 | 84.50–108.00 | 81.7105% | 80.0247% | PASS/PASS | NPU only |

The five original profile medians are all retained, including raw initial calls. The median and range are descriptive summaries of separate service jobs, not confidence intervals, paired trials, sustained-phone measurements or application latency. The quality gate checks every original validation/test window against the original CPU FP32 reference, with zero accuracy/macro-F1 decrease and the declared per-class policy.

### Every rewrite/control comparison

| Model | Rewrite | Direct control | Trace latency reduction | Same-backend full rule | Original CPU quality + NPU-only full rule |
| --- | --- | --- | ---: | --- | --- |
| HAR CNN/19 | rewrite_candidate | fp32 | +8.97% | FAIL | FAIL |
| HAR CNN/19 | rewrite_candidate | direct_dynamic_int8 | +6.58% | FAIL | FAIL |
| HAR CNN/19 | rewrite_candidate | direct_static_qdq | +23.24% | FAIL | FAIL |
| HAR CNN/19 | rewrite_corridor | fp32 | +2.56% | FAIL | FAIL |
| HAR CNN/19 | rewrite_corridor | direct_dynamic_int8 | +0.00% | FAIL | FAIL |
| HAR CNN/19 | rewrite_corridor | direct_static_qdq | +17.84% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_candidate | fp32 | -34.48% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_candidate | direct_dynamic_int8 | -37.65% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_candidate | direct_static_qdq | -62.50% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_corridor | fp32 | -2.30% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_corridor | direct_dynamic_int8 | -4.71% | FAIL | FAIL |
| DSADS TCN/7 | rewrite_corridor | direct_static_qdq | -23.61% | FAIL | FAIL |

**0/12 rewrite/control comparisons pass the original-quality, NPU-only full rule.** The same-backend rule requires quality preservation relative to the direct control and the NPU FP32 reference, plus `min(direct job medians) / max(rewrite job medians) > 1.05`. The stricter column additionally requires both graphs to preserve original CPU FP32 quality and every reported operator in every profile to be on NPU. A mixed deployment remains a measured result; it simply does not qualify as NPU-only.

### QNN input/output boundary ablation

A separate, prespecified **16-job follow-up** changes only `qnn_offload_graph_io_quantization=0` for the two direct static-QDQ graphs. It adds ten profile jobs and all **7,476 validation/test evaluations**, with identical source graphs, compile options, device request and input coverage. The option keeps graph I/O quantization inside QNN rather than offloading those operations to CPU. The compiled `model.onnx` and `model.data` payload hashes match between settings for both models; ZIP container job-directory names differ. Across both studies, 44,856 labeled evaluations reuse 7,476 distinct source windows; they are not 44,856 independent examples.

| Model | Default QDQ µs | QNN I/O µs | Latency reduction | CPU boundary eliminated in all five profiles | Same-graph quality passes | >5% range separation |
| --- | ---: | ---: | ---: | --- | --- | --- |
| HAR CNN/19 | 92.50 | 76.00 | +17.84% | PASS | PASS | FAIL |
| DSADS TCN/7 | 72.00 | 106.50 | -47.92% | PASS | FAIL | FAIL |

Passing same-graph quality here means preserving the static-QDQ baseline on both splits, against both its earlier NPU execution and CPU execution. It does not restore any quality that static QDQ lost relative to FP32. Boundary elimination and latency improvement are separate observations. Vendor-option gains, if observed, belong to the matched direct baseline too; they are not a new Kerneloom quantization algorithm.

![All primary NPU arms and the separate QNN I/O follow-up, with every profile median and quality gate](https://raw.githubusercontent.com/lab-ambient/kerneloom/main/assets/backend-npu.svg)

### Reproduce and interpret

Complete [primary NPU evidence](../experiments/mobile/results/lowlevel-npu/) and [QNN I/O evidence](../experiments/mobile/results/qnn-io/) retain immutable plans, compiled artifacts, full logits, all traces, device snapshots, service job IDs and hashed cross-references to the CPU controls. The single-arm follow-up does not perform a new candidate selection; its dedicated audit references the original CPU and NPU controls by hash. Each derived quality, placement and timing audit can be recomputed without credentials:

```sh
for panel in experiments/mobile/results/lowlevel-npu/* experiments/mobile/results/qnn-io/*; do
  uv run python experiments/mobile/recompute.py "$panel"
done

uv run --no-project --with matplotlib==3.10.8 python experiments/mobile/plot_backends.py --kind cpu
uv run --no-project --with matplotlib==3.10.8 python experiments/mobile/plot_backends.py --kind cpu-repeat
uv run --no-project --with matplotlib==3.10.8 python experiments/mobile/plot_backends.py --kind npu
```

Workflow sources: [HAR CNN/19 primary](https://github.com/lab-ambient/kerneloom/actions/runs/47480275225), [DSADS TCN/7 primary](https://github.com/lab-ambient/kerneloom/actions/runs/47480324160), [HAR CNN/19 I/O](https://github.com/lab-ambient/kerneloom/actions/runs/47476039748), [DSADS TCN/7 I/O](https://github.com/lab-ambient/kerneloom/actions/runs/47476042466).

These results support target-specific decisions, not an accelerator-by-default policy. An algebraic rewrite that improves x86 CPU kernels can be neutral or harmful after QNN compilation. Fewer reported operators or fewer CPU boundaries alone do not prove lower latency. Uncontrolled service/device state and backend overhead have not been isolated causally. Keep direct CPU and accelerator baselines, and independently validate the intended operating mode.

The Android CPU APK still has no QNN provider integration, and an actual HONOR Magic V3 has not been measured. NVIDIA hardware execution, sustained thermal behavior, energy per inference, battery life, application end-to-end latency and a consistent peak-RAM benefit remain unvalidated. Raw vendor load/memory telemetry is retained; it is not relabeled as wearable energy or total-memory evidence.

[Implementation, installation and measurement boundaries](accelerator-backends.md) · [Earlier CPU layout study](lowlevel-results.md).
