# Kerneloom documentation

New: [Reselect measured candidates under new budgets](budget-reuse.md), with real-data comparisons and explicit limitations.

Kerneloom is an offline ONNX optimization toolkit for sensor models. Start with a model you
already have, compare quantized candidates under explicit numerical constraints, and keep a
traceable experiment report. No training is required for the current workflow.

| I want to…                                                | Read                                                            |
| --------------------------------------------------------- | --------------------------------------------------------------- |
| Run a complete local example                              | [Getting started](getting-started.md)                           |
| Understand quantization trade-offs and deployment budgets | [Practical ONNX quantization guide](onnx-quantization-guide.md) |
| Check model and architecture coverage                     | [Model coverage](models.md)                                     |
| Supply my model and sensor windows                        | [Dataset contract](data-contract.md)                            |
| Configure or automate commands                            | [CLI reference](cli.md)                                         |
| See measured deployment gains and all failed runs         | [Deployment results](deployment-results.md)                     |
| Understand the measurements                               | [Benchmark methodology](benchmarks.md)                          |
| Inspect the device harness Linux control data | [Host reference results](mobile-host-results-v2.md) |
| Inspect full Qualcomm CPU task quality and timings | [Real-device results](qualcomm-results.md) |
| Optimize layout and kernel-fusion opportunities | [Algebraic rewrites](algebraic-rewrites.md) · [Full low-level study](lowlevel-results.md) |
| Confirm CUDA, TensorRT or QNN execution and transfer costs | [Accelerator backends](accelerator-backends.md) · [Backend evidence](backend-results.md) |
| Explore validation-gated temporal compute reduction | [Temporal-tail experiment](temporal-tail.md) |
| Build an Android benchmark APK or run Qualcomm cloud comparisons | [Device experiments](../experiments/mobile/README.md) |
| Deploy with Ambit                                         | [Ambit integration](ambit.md)                                   |
| Compare Kerneloom, ONNX Runtime and Ambit                 | [Comparison](comparison.md) · [FAQ](faq.md)                     |
| Diagnose an error                                         | [Troubleshooting](troubleshooting.md)                           |
| Understand implementation boundaries                      | [Architecture](architecture.md)                                 |
| Reproduce the real-data feature-classifier case           | [UCI HAR experiment](../experiments/uci-har/README.md)          |
| Check evidence and planned work                           | [Validation](validation.md) · [Roadmap](roadmap.md)             |
| Understand the hardware and continuous-sensing research plan | [Deployment research](sensor-deployment-research.md)         |

The documentation describes the alpha in this repository. A runnable demonstration is not a
claim of pretrained model quality or production readiness. Source changes and evidence updates
are tracked in the [changelog](../CHANGELOG.md).

## Mixed precision

- [Budgeted INT8/FP32 search](mixed-precision.md) — algorithms, budgets and one-command demo.
- [Input stress tests](stress-testing.md) — exact schema, units, masks and evaluation semantics.
- [Comparison results](mixed-precision-results.md) — all arms, baselines and limitations.

## Structural compression and trained sequence models

- [Calibration-weighted low-rank compression](structural-compression.md) — supported rewrites, budgets and runnable settings.
- [All sequence-model results](sequence-results.md) — 12 trained models on two platforms, tuned ORT and ordinary-SVD controls.
- [Reproduce frozen checkpoints](../experiments/sequence-models/README.md) — exact model binaries and input fingerprints, no retraining.

- [Positioning, audience and reusable public copy](positioning.md)

- [Positioning experiment: protocol and complete outcomes](positioning-experiment.md)
