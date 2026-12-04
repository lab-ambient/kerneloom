# Calibration-weighted structural compression

Kerneloom can change the dimensions of supported ONNX weight operators **before** quantization.
It measures calibration activations, builds a regularized second-moment matrix, and factors
redundant Conv1D / MatMul / Gemm weights into two smaller operators. The resulting FP32 or
INT8 graph is executed and compared with a tuned direct-ORT candidate pool.

This is more than selecting a quantization recipe: the optimizer changes the graph's work.
It still uses ORT for execution and quantization. The method applies established weighted-SVD
ideas; **no claim to have invented SVD, whitening or low-rank compression is made**. Current
results are narrow and include failed quality gates. [See all sequence-model results](sequence-results.md).

## Run it

Prepare the frozen HAR models without training:

```sh
uv sync --locked
uv run python experiments/sequence-models/prepare.py \
  --dataset uci-har --out artifacts/frozen-har
```

Save `settings.json`:

```json
{
  "search_strategy": "structural",
  "factorization_method": "weighted",
  "factorization_energies": [0.99, 0.999, 0.9999],
  "factorization_tokens": 64,
  "calibration_count": 64,
  "max_candidates": 12,
  "quality_policy": "classification",
  "min_accuracy": 0.75,
  "max_accuracy_drop": 0.01,
  "max_macro_f1_drop": 0.01,
  "max_class_recall_drop": 0.05,
  "objective": "latency",
  "min_size_reduction": 0.10,
  "max_latency_ratio": 0.95,
  "timing_rounds": 5,
  "repeats": 500,
  "warmup": 100
}
```

```sh
uv run kerneloom optimize \
  --model artifacts/frozen-har/cnn-seed-19/reference.onnx \
  --calibration artifacts/frozen-har/calibration.json \
  --validation artifacts/frozen-har/validation.json \
  --labels artifacts/frozen-har/validation-labels.json \
  --classification-output logits --settings settings.json \
  --stress-suite experiments/sequence-models/stress.json \
  --out artifacts/structural-run

# If selected.onnx exists:
uv run kerneloom evaluate \
  --reference artifacts/frozen-har/cnn-seed-19/reference.onnx \
  --model artifacts/structural-run/selected.onnx \
  --data artifacts/frozen-har/test.json --run artifacts/structural-run \
  --labels artifacts/frozen-har/test-labels.json --classification-output logits
```

This model is an experimental trained classifier, not a foundation encoder. The complete
[study command](../experiments/sequence-models/README.md) evaluates all 12 models rather than
selecting one favorable model. Your hardware may produce a different selection or no selection.
The supplied file/fidelity/task/latency settings are example deployment requirements, not
universal defaults or application certification.

## Why activation statistics can help

For an operator `Y = XW`, ordinary truncated SVD minimizes weight reconstruction error.
That treats every input direction equally, even when the actual sensor inputs are strongly
correlated or rarely use some directions. The weighted method instead approximates:

```text
C = mean(Xᵀ X) + λ I          λ = 1e-4 × mean(diag(mean(Xᵀ X)))
C = L Lᵀ
Lᵀ W ≈ Uᵣ Sᵣ Vᵣᵀ
A = solve(Lᵀ, Uᵣ Sᵣ)         B = Vᵣᵀ
Y ≈ (X A) B
```

A tiny positive floor handles zero-energy inputs. This uses **uncentered second moments**,
not mean-centered covariance. Rank retains the requested fraction of squared singular-value
energy in the whitened space. A layer is rewritten only when the two factor matrices have
fewer parameters than the original. Shared-weight storage and graph overhead are not assumed
away: final serialized bytes and actual latency are measured separately.

For Conv1D, `X` consists of calibration patches using the original stride, padding and
dilation. The first factor is a temporal convolution with those same attributes; the second
is a pointwise convolution carrying the original bias. Gemm's alpha, beta and transposed
weight layout are preserved. Original input/output bindings stay unchanged.

Calibration uses only the supplied development split, without labels or gradients. Each
record contributes evenly spaced positions: at most the configured count across flattened
rows for MatMul/Gemm, or per batch item for Conv1D. The baseline graph's activations are used for all layers; there is no
sequential factor recovery or fine-tuning. Approximation errors can accumulate between layers.

## Supported scope and budgets

- Constant-weight MatMul, Gemm with `transA=0`, and one-dimensional Conv with `group=1` and
  explicit padding. Grouped/depthwise Conv, Conv2D, fused attention, recurrent operators,
  dynamic-weight attention products and custom operator domains are not structurally rewritten.
- Matrix dimensions are bounded by 2,048; calibration second-moment workspace is capped at
  64 MiB. Conv1D patch extraction has a separate conservative 64 MiB temporary-array budget, checked before allocation. It gathers sampled windows directly instead of materializing fully padded activations; this bounds offline extraction work, not total process or inference RAM. `factorization_tokens` accepts 1–1,024. Model/data contracts retain their existing bounds.
- `factorization_energies` has 1–3 unique values in `(0, 1]`. `factorization_method: "svd"`
  enables the ordinary weight-only ablation. An energy target is **not** a task-accuracy guarantee.
- `structural` starts with six fixed direct recipes (including FP16 storage), followed by
  FP32/INT8 factor candidates for each energy. `ort_tuned` instead tries 12 direct ORT settings.
  These presets include storage independently of the legacy `include_fp16_storage` switch.
- All attempted candidate graphs count toward `max_candidates`; shared activation profiling
  is timed separately and included in total wall time. Failed candidates remain in the report.
  If a factorization adds parameters, it is skipped; if no layer qualifies, that candidate fails.
- Factor graphs are approximations. An unaccepted candidate must not be deployed merely because
  ONNX loads it. Test quality, per-class recall and every stress scenario before deployment.

`compatibility MODEL` now inventories structurally eligible nodes. Eligibility does not prove
that a lower-rank graph will pass quality or run faster. Small matrix operators can be dominated
by dispatch/QDQ overhead, so extra factor operators may hurt latency despite reducing weights.

## Evidence and what is still missing

The first study uses CNNs, residual temporal networks and two-block attention models over
provided sensor windows. This is broader than feature MLPs, but not comprehensive coverage of
pretrained sensor encoders, retrieval tasks, unseen devices, mobile accelerators or realistic
sensor failure distributions. Public test subjects were used in earlier studies. There is no
universal advantage or demonstrated original quantization algorithm.

An Ambit-conforming synthetic factor graph passed native conformance, while failing its
original-model quality gate; that demonstrates runtime compatibility only. The trained study
checkpoints expose logits and require an explicit `values`/`valid` adapter for Ambit export.

Related primary work: [SVD-LLM, activation whitening for low-rank compression](https://arxiv.org/abs/2403.07378).
This implementation targets small supported ONNX sensor graphs and does not reproduce that
paper's LLM experiments or sequential parameter-update method. ORT baseline settings follow
[the official quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
