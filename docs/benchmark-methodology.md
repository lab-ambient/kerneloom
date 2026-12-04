# Benchmark methodology

Kerneloom's reports answer a narrow question: how do these candidate ONNX graphs compare
with this reference, on these inputs, with this backend and these settings?

## What is measured

| Measurement | Interpretation | Does not establish |
|---|---|---|
| ONNX bytes | Serialized graph size | Peak RAM, flash layout or whole-application size |
| Relative L2 | Numeric output deviation relative to reference norm | Task accuracy |
| Cosine similarity | Directional similarity of float outputs | Calibrated confidence or label agreement |
| Exact discrete outputs | Equality of bool/int output values | Semantic correctness of the reference |
| p50 / p95 milliseconds | Warmed `session.run` latency including output allocation | End-to-end sensing latency, cold start or energy |

The reference and candidates use the same CPUExecutionProvider, sequential execution,
thread settings and ORT graph optimizations. Calibration selection is seeded. Timing is
local and order-sensitive, so repeat experiments on idle target hardware before interpreting
small differences. The current tool does not estimate confidence intervals or isolate every
candidate into a separate process.

## Avoid selection leakage

Use calibration to estimate quantization parameters and validation to choose a candidate.
Keep a separate test partition for final measurement. Choose person/source grouping before
windowing and do not tune thresholds after reading test results. Exact duplicate detection
cannot detect near-duplicate windows or pretraining exposure.

The default numerical thresholds are starting points. Define acceptance using the real
application's labeled metrics as well. Aggregate scores can hide condition-specific failures;
inspect missing-channel, noise and amplitude slices separately when your data includes them.

## Reporting a result

Include the source model license/version, dataset/version and split policy, preprocessing,
run settings, hardware, environment, baseline, every attempted candidate and selected model
hash. Report task metrics alongside fidelity when available. State whether results are from
calibration, selection validation or held-out testing.

[The validation record](validation.md) contains a synthetic fixture result. It is a
software regression example, not a leaderboard, reproduced pretrained model or hardware claim.
The separate [UCI HAR case study](../experiments/uci-har/README.md) adds real labeled activity
data with a small trained feature classifier, including rejected candidates and a local latency
regression. It does not establish broader performance or pretrained encoder quality.

## Labeled classification metrics

`evaluate --labels LABELS --classification-output BINDING` adds supervised classification
metrics for an explicit score output. It compares both the original and candidate predictions
with ground truth and reports accuracy, macro F1, per-class F1, support, confusion matrices,
prediction agreement and per-condition metrics. Labels are not used for current optimization
selection; they are supplied to independent evaluation.

The convention is argmax in declared class-index order; ties choose the first index. Macro F1
averages every output class, including absent classes, and a zero F1 denominator contributes
zero. Confusion-matrix rows are true classes and columns are predicted classes. Every batch
row is included. A condition slice without examples of a class can therefore have a low
macro F1 even when its observed examples are correct; inspect support with each score.

This evaluator does not train a frozen classification head, measure retrieval quality or
calibrate probabilities. To evaluate an embedding model, supply a legitimate existing head
in the exported graph or use a separate, documented downstream evaluation. Never treat
embedding coordinates as class logits merely to obtain an accuracy number.

## Cross-platform reproduction

The same UCI HAR script also completed on a clean Ubuntu x86_64 GitHub runner. Unlike the
macOS ARM64 run, the unchanged quality gates accepted a candidate excluding the first linear
layer, with approximately 3% graph-size reduction and slower local latency. The model was
retrained on each platform, so the reference weights are not bitwise identical. See the
[experiment's Linux reproduction](../experiments/uci-har/README.md#independent-linux-reproduction)
for both environments and machine-readable evidence. This is not a universal performance claim.
