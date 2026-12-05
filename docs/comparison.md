# Kerneloom, ONNX Runtime and Ambit

Kerneloom organizes optimization experiments. ONNX Runtime provides the quantization and
execution backend. Ambit provides a separate model-package and inference interface. They fit
at different points in a model's lifecycle.

| Question | Kerneloom | ONNX Runtime | Ambit |
|---|---|---|---|
| Main role | Offline experiment workflow | Model execution and optimization APIs | Package validation and inference |
| Produces quantized graphs | Calls ORT through bounded recipes | Supplies dynamic/static quantization APIs | Consumes a compatible graph |
| Organizes sensor-window manifests | Yes, explicit local JSON/NPZ contract | Caller prepares the calibration reader | Caller supplies package input contract |
| Records candidate quality and failures | Built-in experiment report | Caller can build a workflow around APIs | Package conformance is a different check |
| Required on the deployed device | No | A compatible execution backend is needed | Only when you choose Ambit deployment |
| Current evidence here | Trained sequence and feature studies, with failed outcomes | Upstream documentation and project | Native validation of exported synthetic cases |

ONNX Runtime supports preprocessing, dynamic/static quantization and quantization debugging.
Static quantization uses calibration data; dynamic quantization computes activation parameters
during execution. Quantization can change model accuracy, and excluding sensitive tensors is
one possible mitigation. See the [official quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Choose direct ORT APIs when you already know the recipe and want to control the full process.
Choose Kerneloom when its supported graph profile and repeatable reports fit your experiment.
Choose [Ambit](https://github.com/lab-ambient/ambit) when you want its package/runtime interface.
Kerneloom does not claim better numerical kernels than ORT; it uses ORT's implementation.

The current calibration sampler groups records by input amplitude and boolean coverage. It
is a general heuristic, not learned sensor semantics, an activity classifier or a pretrained
embedding model. Labeled task selection/evaluation and budgeted joint precision search are implemented;
pretrained encoder adapters remain planned work. See [mixed precision](mixed-precision.md).


## PyTorch export and OpenVINO optimization

| Tool | Useful when | Relationship to this repository |
|---|---|---|
| PyTorch | You train, fine-tune or define a model, then export a supported graph | An upstream model authoring/export route; Kerneloom starts after ONNX export |
| OpenVINO / NNCF | You need that ecosystem's model optimization and target runtime | A separate deployment/optimization route, not a backend currently implemented here |

PyTorch's ONNX exporter converts compatible PyTorch programs to ONNX for execution by other
runtimes. Export constraints and supported operators depend on the model and exporter; a
successful PyTorch export still needs to pass Kerneloom's fixed-shape contract.
See [PyTorch's ONNX documentation](https://docs.pytorch.org/docs/stable/onnx.html).

OpenVINO documents NNCF workflows for post-training quantization and training-time compression,
including accuracy-controlled quantization. Kerneloom does not claim that numerical gates or
quantization are unique to this project. Its optimizer measures ORT CPU candidates; a separate explicit-backend confirmation stage covers CUDA, TensorRT and QNN configurations. It has
not benchmarked OpenVINO head to head. See the [official OpenVINO optimization guide](https://docs.openvino.ai/2025/openvino-workflow/model-optimization.html).

There are no verified cross-framework speed or accuracy rankings in this repository. A fair
comparison would use the same model, input contract, hardware, splits and labeled task metrics,
and include failed conversions and backend-specific constraints.

## Can it beat a tuned direct ORT recipe?

The [structural method](structural-compression.md) changes eligible operator ranks before ORT
quantization. It can reduce the work the backend executes. Its weighted-SVD mathematics has
prior art; this repository does not claim a new inference kernel or original quantization math.

The [frozen sequence study](sequence-results.md) compares equal 12-attempt budgets against
an expanded direct-ORT grid and ordinary SVD. One HAR CNN on macOS ARM has 39.87% smaller
files and 7.40% lower p50 than tuned ORT while passing independent clean/stress quality gates.
Only 1/24 model/platform cases meets the strict win criterion; Linux has no strict wins.
It is evidence of a scoped additional capability, not a reason to replace direct ORT universally.

## Does adding CUDA make Kerneloom faster than ORT?

CUDA, TensorRT and QNN are vendor execution routes that direct ORT can use too. Kerneloom's new confirmation harness gives the direct control identical provider options, fixed-buffer execution and timing boundaries. Any graph-rewrite gain must survive that comparison; switching only Kerneloom to an accelerator would confound backend speed with the graph transformation.

[The matched backend study](backend-results.md) retains all three direct controls and both host/bound paths. NVIDIA configuration and fallback tests are implemented, but no NVIDIA hardware performance is claimed. [Installation and provider details](accelerator-backends.md) explain which route applies to each device family.
