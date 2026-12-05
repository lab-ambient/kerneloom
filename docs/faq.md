# Frequently asked questions

## What is Kerneloom?

Kerneloom is an open-source offline optimization toolkit for existing ONNX sensor models. It
runs bounded quantization, weight-storage and graph-rewrite experiments, measures output fidelity and CPU performance,
and selects a candidate only when explicit quality and resource constraints pass.

## Does Kerneloom train a sensor foundation model?

No. The core workflow starts with an exported model. It does not pretrain, distill or fine-tune
models, and does not bundle third-party pretrained weights. Quick-start examples use untrained synthetic
graphs so anyone can exercise the pipeline without dataset access or a training budget. A
separate UCI HAR experiment trains a small feature classifier to create a real-data baseline;
that is not a pretrained sensor foundation model.

## How is it different from ONNX Runtime quantization?

ONNX Runtime supplies the quantization algorithms and execution backend. Kerneloom adds a
repeatable workflow around them: data contracts, split checks, calibration sampling, candidate
limits, explicit quality/resource policies, failure records and reports. Users who only need one known
quantization recipe may prefer calling ONNX Runtime directly.

## How is it related to Ambit?

Kerneloom prepares and measures optimized graphs offline. Ambit loads model packages and runs
inference. Kerneloom can export a compatible Ambit 0.2 package, but neither project requires the
other for its core purpose. An exported graph can also be used in your own compatible ONNX
Runtime application.

## Why does an edge deployment tool use Python?

The experiment process uses the existing Python ONNX/quantization ecosystem. The output is an
ONNX model artifact. Production inference can run in a compatible native runtime; the Python
optimization toolchain does not need to ship with the device.

## What data does it need?

It needs representative, preprocessed input windows in NPZ archives with JSON manifests. Each
manifest declares sample IDs, stable source/person groups and conditions. Calibration and
validation must not share groups, IDs or identical complete input records. The tool checks the
metadata and exact duplicates it is given; it cannot reconstruct missing provenance.

## Does high cosine similarity mean task accuracy is unchanged?

No. Similar embeddings can still produce different downstream predictions, retrieval rankings
or decisions. Numerical fidelity is an experiment filter. Use independent labeled task
metrics and deployment tests before accepting a candidate for a real application. If your
graph exposes actual class scores, `evaluate --labels ... --classification-output ...` reports
classification metrics alongside fidelity. It does not train a head or infer classes from
embedding coordinates.

## Will INT8 always make my model faster or smaller?

No. Operator coverage, graph overhead, hardware, shape and backend all matter. Kerneloom
measures the candidates it can execute, retains failures and may return
`no_feasible_candidate`. File size is measured separately from latency; peak memory and energy
are not measured by the core optimizer. The DSADS experiment harness separately records
whole-process peak RSS; it did not establish a consistent RAM benefit.

## Does it work without ORBIT hardware?

Yes. The inputs are model-ready tensors, so existing permitted datasets or your own recorded
windows can drive experiments. Kerneloom does not emulate ORBIT hardware or prove a sensor's
real-world sensing quality.

## Can I use it commercially?

Kerneloom's original code is licensed under Apache-2.0. Models and datasets have separate
licenses that you must check before use or redistribution. The project is currently an alpha
without a production-support SLA.

## Is it available on PyPI?

No published PyPI release is claimed. Install from the repository or a locally built wheel
using the [installation guide](getting-started.md). The repository and CI are the source of
truth for the current implementation.

## What advantage has been measured?

See [all deployment results](deployment-results.md). Three larger Linux MLPs selected INT8:
74.5% smaller files and 9.5–21.4% lower p50 latency than ORT FP32, within task budgets.
Six ARM storage candidates reduced files 49.3–49.8% with unchanged test accuracy; five
passed independent latency confirmation, one failed at 5.2% regression. Equivalent direct
recipes produce the same graphs. The benefit of Kerneloom is automatically testing and
selecting under explicit budgets; there is no claim of faster execution than those recipes.

## Does Kerneloom have mixed-precision quantization?

Yes: optional greedy/beam search can retain multiple target nodes in FP32 while applying
ORT static per-channel INT8 QDQ to other eligible nodes. It is a budgeted two-tier exclusion
search, not arbitrary bit-width assignment or a custom kernel. FP16 weight storage remains a
separate option with FP32 computation. See [the complete algorithm](mixed-precision.md).

## Is this an original quantization algorithm?

No originality claim is established. ORT provides the quantizers; sensitivity-guided mixed
precision and beam search have prior art. The toolkit implements explicit stress-aware
selection, candidate budgets and reproducible evaluation. Read [all comparison outcomes](mixed-precision-results.md)
before inferring an advantage over direct recipes or random search.

## Does passing stress tests mean my model is fully robust?

No. It means the candidate passed the declared finite scenarios and quality thresholds on
the supplied data. A weak FP32 reference can remain weak under stress. Absolute task scores,
optional minimum accuracy, independent recordings and target-device checks still matter.

## What does structural compression add beyond calling ORT?

It uses calibration activations to rewrite eligible Conv1D/MatMul/Gemm operators as two smaller
factors before quantization. ORT still executes the resulting ONNX graph. Weighted SVD is
established mathematics; this is a graph-optimization capability, not an invented kernel.

The repository includes 12 original trained sequence checkpoints for reproduction without
training. Across 24 model/platform cases, one macOS HAR CNN is 39.87% smaller and has 7.40%
lower p50 than the tuned direct-ORT deployment, passing all independent quality gates. Linux
has no strict wins. See [all outcomes](sequence-results.md) and [supported scope](structural-compression.md).

## Can I use CUDA on a Snapdragon Android phone?

CUDA targets NVIDIA hardware. Snapdragon acceleration uses a different stack, including Qualcomm QNN with the HTP/NPU or GPU backend. Kerneloom provides separate explicit configurations and reports them separately. CUDA Graph replay and fixed device buffers are implemented in the NVIDIA runner; actual NVIDIA execution remains unvalidated here. A phone's chipset family alone does not certify the same behavior as a cloud catalog device.

Use [the backend guide](accelerator-backends.md) for setup and [the result report](backend-results.md) for completed evidence, failures and measurement boundaries.
