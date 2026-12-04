# Budgeted mixed-precision search

Kerneloom can jointly retain multiple ONNX target nodes in FP32 while quantizing other eligible
nodes with static per-channel INT8 QDQ. A bounded greedy or beam search ranks measured
candidates using clean and optional stressed-input quality, file size and actual ORT CPU
latency. The result is standard ONNX, a recorded precision plan and an auditable experiment.

This is a new capability in this toolkit, **not a claim to have invented mixed precision,
sensitivity search or quantization**. ONNX Runtime supplies the transforms and kernels.
INT4, arbitrary bit-width assignment, FP16 arithmetic, QAT and custom kernels are not implemented.

## One-command demonstration

```sh
uv run kerneloom demo --run --architecture tcn --mixed-precision \
  --out artifacts/mixed-demo
```

Open `artifacts/mixed-demo/run/report.html`. This uses an **untrained synthetic TCN**, a
12-candidate beam budget, explicit noise/offset/channel-loss scenarios and separate
calibration, validation and test data. `stress.json` records the exact perturbations. No GPU,
training, checkpoint download or account is needed. A rejection is a valid result; the tool
does not relax thresholds to manufacture a deployable candidate.

## Use your own model

Save these settings as `settings.json`:

```json
{
  "search_strategy": "beam",
  "beam_width": 3,
  "max_candidates": 16,
  "calibration_count": 64,
  "seed": 7,
  "objective": "size",
  "max_latency_ratio": 1.05,
  "min_size_reduction": 0.10,
  "timing_rounds": 3,
  "max_relative_l2": 0.10,
  "min_cosine": 0.99
}
```

```sh
uv run kerneloom optimize \
  --model encoder.onnx --calibration data/calibration.json \
  --validation data/validation.json --settings settings.json \
  --stress-suite stress.json --out artifacts/mixed-run

# Only when selected.onnx exists:
uv run kerneloom evaluate \
  --reference encoder.onnx --model artifacts/mixed-run/selected.onnx \
  --data data/test.json --run artifacts/mixed-run
```

The second command checks development/test overlap and automatically applies the **saved
stress suite and selection quality policy**. It reports `quality_pass`; resource confirmation
is explicitly `null` because this command does not remeasure latency. Rebenchmark on the target.
Supplying a different suite with `--run` is rejected. Without `--run`, an arbitrary comparison
is possible but the tool cannot audit its development provenance.

For a classifier, choose `quality_policy: "classification"`, pass validation labels with
`optimize --labels ... --classification-output ...`, and provide separate test labels to
`evaluate`. Classification uses accuracy, macro F1 and per-class recall gates instead of
L2/cosine acceptance. Optional `min_accuracy` sets an absolute accuracy floor across clean
and every stress scenario. Without this floor, preserving an already-poor FP32 model can pass.

## Four strategies

| Setting | Candidate generation | Intended use |
|---|---|---|
| `recipes` (default) | Existing dynamic/static recipes and one-node FP32 exclusions | Backward-compatible simple baseline |
| `random` | Seeded, unique random nonempty proper exclusion sets | Equal-upper-budget search baseline |
| `greedy` | Measured singleton probes, then one best parent per exclusion depth | Lower-width adaptive search |
| `beam` | Measured singleton probes, then up to `beam_width` parents per depth | Explore interacting precision assignments |

All strategies start with dynamic INT8, random-calibrated static QDQ and stratified-calibrated
static QDQ. Adaptive/random strategies place optional FP16 **storage** next; the legacy
`recipes` strategy keeps its original ordering, appending storage last. A candidate budget
can truncate either list. Failed builds and every sensitivity probe consume budget too.
Maximum `max_candidates` is 32. There is no hidden uncounted search or automatic retraining.

For adaptive search, approximately half the remaining budget is reserved for singleton probes
and half for joint assignments. If the graph has many eligible nodes, probes cover a prefix
in graph order, not all nodes. The report lists `singleton_probes` and `target_nodes` so this
limitation is visible. Two-target graphs have no nontrivial joint exclusion: excluding both
would leave no target quantized. Untargeted operators already remain in their original form.

Parents are ranked by feasibility, then normalized quality/resource constraint violations,
then the selected size or measured-latency objective, with stable name tie-breaking. Quality
ranking uses the worst clean/stress case. Expansion adds one FP32 exclusion at a time and
round-robins parents to avoid spending an entire partial level on one branch. Duplicate sets
are skipped. Beam search can miss a better assignment, especially with a small budget or
non-monotonic layer interactions; it is not a global optimum solver.

`random` samples exclusion-set cardinality uniformly, then nodes without replacement.
It is not uniform over all subsets. Bounded rejection sampling falls back to deterministic
completion when the space is small. Seeds reproduce proposals, calibration and perturbations;
latency-based decisions can still change with host timing noise.

## What the measurements mean

Every candidate uses the same calibration count, reference, ORT threading and declared quality
policy. Static search candidates share stratified calibration records. Actual ORT `session.run`
latency includes graph conversion boundaries and fusion behavior; no additive per-layer latency
prediction is substituted for execution. Timing excludes loading and frontend preprocessing.

`excluded_nodes` and `precision_plan` describe **requested** FP32 exclusions, not a hardware
instruction trace. `graph_operator_counts` records the emitted graph, including Q/DQ nodes.
An excluded operator may consume a dequantized tensor shared with another path; exclusion does
not guarantee isolation from upstream quantization error. ORT decides execution fusion.

`report.json` preserves settings, candidates, failures, numerical/task metrics per stress case,
model hashes, calibration IDs, search ranks, candidate count, elapsed search time and stop reason.
The search time includes graph preparation, reference evaluation, candidate generation and
measurement after dataset loading; it is not just the proposal algorithm's time. Selection
requires every declared quality scenario, resource budgets and a strict objective improvement.

## Research boundary and related work

- [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
  documents static/dynamic quantization, exclusions and accuracy debugging.
- [Mixed Precision Post Training Quantization of Neural Networks with Sensitivity Guided Search](https://arxiv.org/abs/2302.01382)
  studies sensitivity-guided mixed-precision search.
- [A Practical Mixed Precision Algorithm for Post-Training Quantization](https://arxiv.org/abs/2302.05397)
  studies calibration-based precision selection and hardware constraints.

This implementation is not a reproduction of either paper. Its specific engineering scope is
budgeted ORT INT8/FP32 exclusion search with explicit sensor-input stress policies and
provenance-preserving evaluation. New scientific advantage must be established by controlled
experiments, not inferred from implementing these ideas.

Read the [stress suite contract](stress-testing.md) and the
[search comparison study](mixed-precision-results.md).
