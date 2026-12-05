# Backend-aware algebraic rewrites

Kerneloom now offers an opt-in `algebraic` search strategy. It changes how standard ONNX operators are expressed so the target runtime can select and fuse different kernels. It preserves temporal positions, receptive fields and external bindings. It does not thin the time axis, retrain a model, or require a custom runtime.

**Measured scope:** independent x86 confirmation with ORT 1.32.0 preserves full test accuracy and macro F1 while reducing FP32 median latency by 18.22% (UCI HAR CNN) and 12.06% (DSADS TCN). Earlier ORT 1.23.2 confirmation measured 21.88% lower latency for the CNN on a different CPU. Neither tested ARM host platform establishes a full-rule win. The separate 80-job Snapdragon CPU follow-up has 0/2 full-rule wins; primary and supplementary timings do not establish consistent phone acceleration. This is a target-dependent result, not universal superiority over ORT. [Full study and limitations](lowlevel-results.md).

## What the passes do

| Pass | Transformation | Guardrails |
| --- | --- | --- |
| Conv1D layout lifting | Express a 1D convolution as Conv2D with singleton height or width | Preserve stride, dilation, groups and explicit asymmetric padding; retain all samples |
| Layout corridor fusion | Move ReLU before a singleton squeeze and bypass matching squeeze/unsqueeze pairs | Preserve exposed outputs and branches; keep rank conversions needed by other consumers |
| Cross-layer equalization | Positively rescale adjacent Conv–ReLU–Conv channels, compensating the following weight tensor | Ungrouped constant FP32 weights; shared constants cloned; shared intermediate branches excluded |
| Global pooling | Replace a full spatial ReduceMean with GlobalAveragePool and optional squeeze | Only the same complete spatial axes, preserving output rank |
| Pointwise matrix multiplication | Express a stride-one, unpadded, ungrouped 1×1 Conv as MatMul | Preserve bias and tensor layout; unsupported cases remain visible |

These are established algebraic identities and reparameterizations. [Cross-layer equalization was published by Nagel et al.](https://arxiv.org/abs/1906.04721). We claim neither a new quantization algorithm nor a custom convolution kernel. Floating-point summation, fusion and quantization can change numerical results; mathematical equivalence does not replace target validation.

The first layout-only CNN candidate caused multiple packed-layout reorder boundaries and unfused ReLUs. The corridor pass removes unnecessary transitions so the measured x86 backend retains its internal NCHWc representation. It emits ordinary ONNX, not NCHWc-specific operators. Optimized diagnostic graphs are platform-specific and are never used as portable deployment artifacts.

## Run the optimizer

Prepare the frozen example without training:

```sh
uv run python experiments/sequence-models/prepare.py \
  --dataset uci-har --out artifacts/algebraic-source
```

Save a settings file, for example `algebraic-settings.json`:

```json
{
  "search_strategy": "algebraic",
  "objective": "latency",
  "max_candidates": 19,
  "calibration_count": 64,
  "quality_policy": "classification",
  "min_accuracy": 0.75,
  "max_accuracy_drop": 0.0,
  "max_macro_f1_drop": 0.0,
  "max_class_recall_drop": 0.05,
  "min_size_reduction": 0.0,
  "max_latency_ratio": 0.95,
  "threads": 1,
  "timing_rounds": 5,
  "warmup": 100,
  "repeats": 1000
}
```

```sh
uv run kerneloom optimize \
  --model artifacts/algebraic-source/cnn-seed-19/reference.onnx \
  --calibration artifacts/algebraic-source/calibration.json \
  --validation artifacts/algebraic-source/validation.json \
  --labels artifacts/algebraic-source/validation-labels.json \
  --classification-output logits \
  --stress-suite experiments/sequence-models/stress.json \
  --settings algebraic-settings.json --out artifacts/algebraic-run
```

The 19-attempt engine budget contains seven rewrite pipelines and twelve direct recipes from the existing tuned-ORT grid, including the explicitly labeled FP16-storage control. Smaller budgets run a deterministic prefix, starting with three direct quantization controls. Unsupported transformations consume an attempt and remain as failures. All candidates run through the existing fidelity, classification, stress and resource checks. The original optimized FP32 graph remains the reference. A direct recipe or no candidate can be the correct outcome.

`min_size_reduction: 0` imposes no file-size saving requirement: equivalent layout metadata may make the model slightly larger. The latency ratio is an aggregate local measurement, not a confidence bound. Independently confirm timing on the deployment hardware.

If `selected.onnx` exists, evaluate the independent split:

```sh
uv run kerneloom evaluate \
  --reference artifacts/algebraic-source/cnn-seed-19/reference.onnx \
  --model artifacts/algebraic-run/selected.onnx \
  --data artifacts/algebraic-source/test.json \
  --labels artifacts/algebraic-source/test-labels.json \
  --classification-output logits --run artifacts/algebraic-run
```

The evaluation reuses the recorded policy and stress suite. Inspect `quality_pass`; a selected validation candidate can still fail test evaluation. The supplied public cohorts have prior project exposure and are not a new external certification set.

## Use a pass directly

```python
from kerneloom.rewrites import rewrite

metadata = rewrite("reference.onnx", "layout-candidate.onnx", kind="layout_h")
```

Other pipelines are `layout_w`, `equalized_layout_h`, `lift_h`, `lift_w`, `global_pool` and `pointwise`. Direct use only builds a candidate. It does not establish quality or speed. Outputs are never overwritten, intermediate stages are cleaned up, unsupported graphs fail explicitly, and external bindings are checked after rewriting.

## Runtime settings are a separate comparison

[ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html), arena/memory-pattern settings and [preallocated I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) are available to direct ORT users. The study applies the same settings grid to both arms and does not count those configuration improvements as a Kerneloom algorithm advantage. CPU latency gains do not establish RAM, power, thermal or battery-life savings.
