# CLI reference

Run `kerneloom --help` or `kerneloom <command> --help` for installed-version arguments.
From a source environment, prefix commands with `uv run`.

| Command | Purpose |
|---|---|
| `doctor` | Report the environment and check the CPU runtime |
| `demo --out DIR` | Create an untrained synthetic MLP fixture and three data splits |
| `demo --run --out DIR` | Create fixtures, optimize and evaluate a selected candidate |
| `demo --architecture NAME --out DIR` | Select `mlp`, `conv`, `tcn`, `lstm` or `attention` synthetic fixtures |
| `inspect MODEL` | Return the supported graph contract and file hash |
| `compatibility MODEL --data JSON` | Load the graph, inventory recipe targets and optionally execute representative inputs |
| `optimize --model MODEL --calibration JSON --validation JSON --out DIR` | Run bounded optimization experiments |
| `evaluate --reference MODEL --model CANDIDATE --data JSON --run DIR` | Measure independent fidelity and check prior-run provenance |
| `export-ambit --model MODEL --cases JSON --out DIR` | Write an Ambit 0.2 package for native validation |

## Optimization settings

Pass `--settings path/to/settings.json` to `optimize`. The file must be a strict JSON object;
unknown keys and non-finite values are rejected.

```json
{
  "calibration_count": 32,
  "seed": 0,
  "repeats": 100,
  "warmup": 10,
  "threads": 1,
  "max_candidates": 6,
  "max_relative_l2": 0.1,
  "min_cosine": 0.99,
  "objective": "size"
}
```

| Setting | Meaning |
|---|---|
| `calibration_count` | Maximum records used by a static calibration recipe; bounded by available records |
| `seed` | Seed for reproducible calibration selection |
| `repeats`, `warmup` | Measured invocations and excluded warmup invocations |
| `threads` | ORT intra-op threads; candidates and baseline share the setting |
| `max_candidates` | Total candidate-attempt budget (1–32), including probes and failures; not a promise to use it all |
| `max_relative_l2` | Maximum allowed relative L2 error |
| `min_cosine` | Minimum allowed cosine similarity |
| `objective` | `size` minimizes graph bytes; `latency` minimizes measured p50 |

Numerical thresholds are illustrative defaults, not task-level guarantees. Every non-float
output must match exactly. A candidate must also strictly improve the selected resource objective.
With the size objective, a smaller graph can still be slower; inspect both measurements.

## Automation and exit behavior

Successful commands print JSON to standard output. Validation and command errors print a
message to standard error and return a nonzero status. `optimize` returning
`no_feasible_candidate` is a successful completed experiment: inspect its `status`, do not
assume that a zero exit status implies `selected.onnx` exists. `evaluate` returns measured
fidelity and, when explicitly configured, classification metrics; it is not a task-quality
certification or a new selection step.

Each optimization directory includes the reference graph, prepared graph, successful candidate
graphs, `report.json` and `report.html`. `selected.onnx` exists only when a candidate qualifies.
Failed candidate graph files are removed but error records remain in `report.json`.

Always pass `--run` for an evaluation tied to a previous optimization. Without it, `evaluate`
can compare arbitrary compatible graphs but cannot check overlap with prior development data.

## Classification evaluation

If the graph exposes real class scores and you have independent ground truth, supply both
label arguments together:

```sh
uv run kerneloom evaluate \
  --reference classifier.onnx \
  --model artifacts/classifier-run/selected.onnx \
  --data data/test.json --run artifacts/classifier-run \
  --labels data/test-labels.json --classification-output logits
```

`logits` is an example binding name; use the actual exported score output. The optional `task`
section reports reference and candidate accuracy, macro F1, per-class F1, support and confusion
matrices, plus candidate-minus-reference deltas, prediction agreement and condition slices.
The [label contract](data-contract.md#optional-classification-labels) requires an explicit
finite float `[batch, classes]` output and exactly matched sample IDs.

`evaluate` reports measurements and does not reselect the model. `optimize` uses numerical
fidelity by default; the explicit classification policy below can instead gate selection on
validation labels. Test labels belong only in independent evaluation.


## Check a supplied model

```sh
uv run kerneloom compatibility encoder.onnx --data data/validation.json
```

The result includes runtime loading, operator counts, targeted/untargeted nodes per recipe and,
when `--data` is provided, finite-output execution results. Without data it does not execute
real input cases. Target eligibility does not guarantee a successful transformation, numerical
quality, task accuracy or a resource benefit; run `optimize` and independent evaluation next.

`export-ambit --verify-with /absolute/path/to/ambit` runs native validation before committing the output directory. Validation failure or timeout aborts export. Omit it only when you will validate the package separately on the target.

## Explicit deployment policies

The default `quality_policy` remains `fidelity`. To choose on supervised validation metrics,
set `quality_policy` to `classification` and pass `optimize --labels VALIDATION_LABELS
--classification-output values`. These are **validation labels**, not final-test labels.
The same strict labels format used by evaluate applies. All classes need validation support.

```json
{
  "quality_policy": "classification",
  "max_accuracy_drop": 0.01,
  "max_macro_f1_drop": 0.01,
  "max_class_recall_drop": 0.05,
  "objective": "size",
  "max_latency_ratio": 1.05,
  "min_size_reduction": 0.10,
  "timing_rounds": 5,
  "include_fp16_storage": true,
  "max_candidates": 7
}
```

Drops are absolute fractions: 0.01 means one percentage point. The task policy explicitly
replaces numeric L2/cosine acceptance, not discrete-output matching; all numerical metrics
remain recorded. `max_latency_ratio` defaults to null (no latency budget), `min_size_reduction`
to 0 (no minimum size budget), and `timing_rounds` to 1. The optional storage recipe is appended
after existing candidates; set max_candidates high enough to include it. It stores weights as
FP16 but restores FP32 computation via Cast; it does not promise half the RAM or faster inference.
A validation pass is not a guarantee of held-out or target-device performance.

## Mixed precision and stress testing

`demo --run --architecture tcn --mixed-precision --out DIR` runs a complete synthetic beam
search with explicit input stress scenarios. `--mixed-precision` requires `--run`.

`optimize --stress-suite FILE` applies a strict version-1 perturbation suite during selection.
`evaluate --run DIR` automatically reuses that suite; an explicitly different `--stress-suite`
is rejected. Without `--run`, `evaluate --stress-suite FILE` measures an arbitrary comparison
without development-split provenance checks.

Additional settings:

| Setting | Default | Contract |
|---|---|---|
| `search_strategy` | `recipes` | `recipes`, `random`, `greedy`, `beam`, `structural`, `ort_tuned`, or `algebraic` |
| `beam_width` | `3` | Integer 1–8; used by beam search |
| `min_accuracy` | `null` | Optional absolute floor 0–1; requires classification policy |

Read the [algorithm and ordering](mixed-precision.md) and [stress schema](stress-testing.md).
Every declared stress scenario must pass. Evaluation with a prior run returns `quality_pass`
(or null if classification labels are missing), and `resource_pass: null` because target latency
is not remeasured by `evaluate`. A zero exit code means evaluation completed, not that quality passed.

## Structural compression and tuned ORT

`search_strategy: "structural"` compares six direct recipes and two factor graphs per energy
(FP32 and INT8). `search_strategy: "ort_tuned"` uses a 12-candidate direct ORT grid. Both include
FP16 storage in their common six independently of `include_fp16_storage`. Set `max_candidates`
to 12 to attempt the full default grids; all failures consume attempts.

| Setting | Default | Contract |
|---|---|---|
| `factorization_method` | `weighted` | Calibration second-moment weighting, or `svd` for the weight-only control |
| `factorization_energies` | `[0.99, 0.999, 0.9999]` | 1–3 unique finite numbers in `(0,1]`; rank-energy targets, not accuracy guarantees |
| `factorization_tokens` | `64` | Integer 1–1,024; caps sampled activation positions |

`compatibility` also lists structural targets. Workspace limits, skipped operators, complete
classification settings and independent evaluation are in the [structural guide](structural-compression.md).

## Algebraic layout search

`search_strategy: "algebraic"` compares guarded standard-ONNX layout and reparameterization candidates with direct ORT controls. Set `objective: "latency"` and `min_size_reduction: 0` when file savings are not required. The full 19-attempt grid contains twelve direct recipes and seven rewrite pipelines; unsupported attempts remain visible. See the [complete settings and evaluation example](algebraic-rewrites.md) and [all target-dependent results](lowlevel-results.md).

## Explicit backend confirmation

`benchmark-backends --reference ORIGINAL --model CANDIDATE --data MANIFEST --out DIR` confirms a frozen pair with CPU by default. Add `--configs FILE` for a JSON list of explicit backend configurations and pair `--labels FILE` with `--classification-output NAME` for task-quality gates. Defaults: five rounds, 50 warmups, 300 calls per arm/path/round. `--rounds`, `--warmup` and `--repeats` are bounded integers. The output directory must not already exist.

The report retains all backend failures, raw output arrays, actual provider placement and separate host/bound timing. Exit 1 means one or more execution attempts failed; exit 2 means invalid inputs/configuration. Exit 0 means execution completed successfully, not that the candidate won. Without labels, task-quality and accuracy-preserving-win fields are null. `optimize` remains CPU-based. See [backend setup, GPU dependencies and complete semantics](accelerator-backends.md).
