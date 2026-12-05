# CUDA, TensorRT and Qualcomm acceleration

Kerneloom can now execute and compare frozen ONNX graphs through explicit backends, using `kerneloom benchmark-backends`. This is a separate deployment confirmation stage: the existing `optimize` search still measures CPU candidates. An x86-selected graph must earn its result again on each accelerator.

The implementation supports CPU, CUDA, CUDA Graph replay, TensorRT with explicit CUDA partitions, and QNN HTP/GPU library configurations. **CPU execution and failure handling are tested; NVIDIA hardware performance is not yet validated.** The development machine is ARM64 without CUDA, and the repository currently has no NVIDIA self-hosted runner. Availability checks never substitute CPU results for GPU measurements. A separate Qualcomm cloud study uses the existing authenticated service rather than this local Python runner; its placement and full-quality results are reported separately.

## What CUDA contributes—and where it applies

CUDA targets NVIDIA GPUs. It is not the accelerator API for a Snapdragon phone. For NVIDIA, the useful techniques here are fixed-address device buffers, synchronized I/O binding, CUDA Graph replay to reduce launch overhead, and explicit convolution-padding options. Graph replay requires fixed input/output shapes and addresses and compatible all-CUDA partitions; the runner serializes access and rejects unsupported execution. See [ORT CUDA documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

TensorRT is an additional compiler/backend route, with optional FP16 execution. Its engine and timing caches are deliberately disabled in the initial confirmation harness, avoiding stale cross-device caches. A production cache must be scoped by graph, shapes, precision, GPU architecture, runtime versions and builder options. See [TensorRT EP documentation](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html).

For Snapdragon, the corresponding route is Qualcomm QNN/Hexagon HTP (NPU) or the QNN GPU backend. Some graphs can partition across CPU and accelerator. A successful compilation alone proves neither full offload nor a speedup. See [QNN execution and fallback configuration](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html).

## Implemented execution safeguards

- Inspect every fixed-shape input/output and preserve the graph's external contract.
- Require the requested provider to be installed and actually initialized. Disable ORT's runtime fallback and, for accelerator targets, disable CPU partition fallback.
- Inspect an instrumented first execution for actual provider kernel events. TensorRT may explicitly use CUDA partitions, but requires at least one observed TensorRT event. Missing/unknown placement and all-CPU fallback are failures.
- Allocate fixed I/O buffers once; update their contents for each sample. CUDA graphs never change their addresses. CPU output copies prevent later calls from mutating previously returned values.
- Synchronize bound execution before stopping the timer. An asynchronous enqueue is not reported as completed inference.
- Separate raw per-round timings, session creation, the instrumented first call, and full-data quality. Instrumented startup is not a cold-start benchmark.
- Apply identical backend settings to the direct graph and candidate. CUDA's own Conv1D padding option is included as a direct baseline configuration. These ORT/vendor options are not Kerneloom algorithm innovations.

`workspace_bytes` configures CUDA's arena limit and TensorRT builder workspace where applicable. It is not a total GPU-memory cap. Fixed input/output buffers have a separate 64 MiB guard. QNN internal allocations and whole-process peak RAM are not bounded or measured by these options.

## Run a matched comparison

Use the CPU installation for a first functional check. Prepare a trained model and a frozen candidate as described in [algebraic rewrites](algebraic-rewrites.md), or use your own compatible fixed-shape ONNX files and dataset manifest:

```sh
kerneloom benchmark-backends \
  --reference original.onnx --model candidate.onnx \
  --data test.json --labels test-labels.json \
  --classification-output logits --out backend-report
```

For NVIDIA, use an isolated environment containing **one** ORT distribution: install the appropriate `onnxruntime-gpu`, NumPy and ONNX, then install Kerneloom with `--no-deps`. Do not install CPU `onnxruntime` over the GPU wheel. CUDA/cuDNN and, for TensorRT, NVIDIA's TensorRT libraries must match the chosen ORT build. `uv run` in the repository's default CPU environment will restore its CPU dependency, so invoke the isolated environment's executable directly. Verify with `python -c 'import onnxruntime as o; print(o.get_available_providers())'`, then perform actual model confirmation. Follow the official installation/version tables; no NVIDIA libraries or GPU rental are silently provisioned.

Save `backends.json`:

```json
[
  {"backend": "cuda"},
  {"backend": "cuda", "cuda_conv1d_pad_to_nc1d": true},
  {"backend": "cuda_graph"},
  {"backend": "cuda_graph", "cuda_conv1d_pad_to_nc1d": true},
  {"backend": "tensorrt"},
  {"backend": "tensorrt", "tensorrt_fp16": true}
]
```

```sh
kerneloom benchmark-backends \
  --reference original.onnx --model candidate.onnx \
  --data test.json --labels test-labels.json \
  --classification-output logits --configs backends.json \
  --rounds 5 --warmup 100 --repeats 1000 --out nvidia-report
```

CUDA TF32 defaults to **off** in this harness; it is an explicit opt-in setting. TensorRT FP16 is a separate candidate configuration, not FP16 weight storage. The TensorRT compiler may use its own precision/tactics; disabling its FP16 flag is not a bit-identical FP32 guarantee. Every configuration still undergoes output and task evaluation.

Local QNN configuration requires an appropriate ORT build, QNN SDK libraries, supported device and explicit `qnn_backend_path`, for example `{"backend":"qnn_htp","qnn_backend_path":"/opt/qnn/lib/libQnnHtp.so"}`. Choosing a filename is not proof of physical placement; retain the kernel profile and device-specific telemetry. The current static-contract loader does not accept arbitrary external-data or custom-domain compiled context models.

## Read the report correctly

Each direct/candidate pair is evaluated on **every supplied sample** through both host and bound paths. The report retains output tensors with SHA-256 hashes, fidelity to the original graph's CPU execution, labeled confusion matrices and condition-specific accuracy/macro F1. With labels, a full-rule observation requires both arms to preserve CPU-reference quality, the candidate to preserve same-backend direct quality, and more than 5% separation between all round medians. Without labels, no task-accuracy win is inferred. This descriptive gate is not a confidence interval or a guarantee on future data.

The timing modes are different workloads:

| Mode | Included | Excluded |
| --- | --- | --- |
| `host` | Runtime call, host/device transfers required by that path, output materialization | Acquisition, preprocessing, feed validation, loading |
| `bound` on CUDA/TensorRT | Bound runtime call and output synchronization | Explicit input updates/copies and host output reads |
| `bound` on CPU/QNN | Host-bound runtime call; any provider-internal transfers | Explicit host-buffer updates and returned-output copies |

Compare the same boundary within a backend. A resident GPU forward is not end-to-end sensor latency. Smaller models may be dominated by transfer, dispatch or device wake-up costs; batching changes latency and the workload and needs its own protocol.

All failures remain in the report. `complete: true` means all requested attempts resolved, including unsupported configurations. The CLI exits **1** if any backend attempt failed, **2** for invalid input/configuration, and **0** when all execution attempts succeeded. Successful execution does not mean the candidate won.

## Reproducible frozen-model matrix

[The backend confirmation workflow](https://github.com/lab-ambient/kerneloom/actions/workflows/backend-confirm.yml) compares the same two frozen corridor candidates against direct FP32, dynamic INT8 and static QDQ. It includes every original validation/test window, keeping the splits as separate quality conditions, five shuffled rounds and both timing boundaries. No results select a new graph. All raw timings, output tensors, execution profiles and failures are uploaded.

The `cpu` target uses hosted Linux. The `nvidia` target requires an existing trusted Linux x64 runner labeled `kerneloom-nvidia`, with compatible driver/CUDA/cuDNN/TensorRT libraries. It is manual-only, does not run untrusted pull-request code on a GPU host, does not provision a paid GPU, and never falls back to a CPU worker. GPU measurements remain unavailable until that actual workflow completes on supported hardware.

## Next optimization decisions

Prioritize measured partition boundaries and unnecessary transfers before writing custom kernels. For continuous sensing, test dispatch cost, load cost, batching delay and sustained operating modes separately. A custom CUDA/Triton kernel is justified only when profiling identifies a concrete uncovered operator or fusion and its numerical contract can be tested. It will not help the Snapdragon NPU path automatically.

The goal is target-specific deployment value with preserved task quality. Neither adding a vendor backend nor renaming a standard optimization establishes original algorithms, universal ORT superiority, power savings or production readiness across all devices.
