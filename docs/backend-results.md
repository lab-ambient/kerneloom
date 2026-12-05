# Explicit backend and transfer-boundary results

## Independent hosted CPU confirmation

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

## Accelerator evidence status

The CUDA/CUDA Graph/TensorRT runner, strict provider checks, full-quality comparator and manually dispatched NVIDIA workflow are implemented. **No NVIDIA GPU measurements have been completed.** CPU tests and CUDA option tests are not GPU correctness or performance validation. The repository has no NVIDIA self-hosted runner at the time of this study.

[The isolated GPU-wheel CI check](https://github.com/lab-ambient/kerneloom/actions/runs/47475025368) installed `onnxruntime-gpu==1.32.0` without the CPU distribution. The runtime registered CUDA and TensorRT providers, but actual accelerator initialization was unusable on the CPU worker. All three requested configurations were explicitly rejected, with no timing or speed comparison emitted. This tests packaging and fallback rejection, not GPU execution. It demonstrates why listing an available provider is insufficient proof of hardware acceleration.

A separate Qualcomm `onnx_npu` follow-up uses the same ten frozen graphs and all original windows. Preliminary downloaded profiles confirm real NPU placement for both original FP32 graphs and some transformed graphs; at least one static-QDQ graph uses mixed CPU/NPU execution. These partial observations do not establish completed quality or acceleration. Final conclusions require the complete job journals and full-data results, with mixed placement retained explicitly.

[Implementation, installation and measurement boundaries](accelerator-backends.md) · [Earlier CPU layout study](lowlevel-results.md).
