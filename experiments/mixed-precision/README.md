# Budgeted mixed-precision and stress-gate study

This study compares five search configurations on the six existing DSADS feature MLPs.
The committed [protocol](protocol.json) and [stress suite](stress.json) were fixed before the
first run in implementation commit `24eea13`. All outcomes are published. The macOS study
found **no selection advantage over direct dynamic INT8**; it also found slower INT8 execution
than optimized FP32 under this size-focused protocol. There is no latency acceptance gate here.

Read [the complete results](../../docs/mixed-precision-results.md) and
[the implemented algorithm](../../docs/mixed-precision.md). A separate engineered regression
test verifies that jointly preserving two sensitive branches succeeds where single-node
exclusions fail. That test is not evidence of sensor-model accuracy or a cross-framework win.

## Reproduce without retraining

If you already ran the original DSADS experiment and kept its model/data artifacts:

```sh
uv sync --locked
uv run python experiments/mixed-precision/run.py \
  --source artifacts/dsads-protocol-v1 --out artifacts/mixed-precision-v1
uv run python experiments/mixed-precision/summarize.py \
  --input artifacts/mixed-precision-v1/results.json --platform macos \
  --source artifacts/dsads-protocol-v1
```

Use `--platform linux` on Linux. Always use fresh run directories. The summary command writes
tracked evidence and regenerates the documentation tables; review its diff before committing.
The large uncompressed JSON is retained in the local run directory. Public `.json.gz` files
preserve every candidate, calibration ID, task confusion matrix, condition slice and failure.
Compact JSON omits repeated calibration IDs and detailed confusion matrices, retaining all
candidates and all aggregate decisions. SHA-256 hashes link compact and compressed/raw records.

## Reproduce from scratch

```sh
uv run --with-requirements experiments/dsads/requirements.txt \
  python experiments/dsads/run.py --out artifacts/dsads-protocol-v1
# Then run the comparison commands above.
```

The original harness downloads the ~163 MB UCI archive, verifies its pinned hash and trains
six small MLPs using the original fixed 40-epoch protocol. No GPU or paid service is required.
It also reruns the original deployment measurements; that cost is not included in this
study's search time. `reproduce-mixed-precision` is the manual GitHub Actions equivalent.

Data: [UCI Daily and Sports Activities](https://doi.org/10.24432/C5C59F), Billur Barshan and
Kerem Altun (2010), CC BY 4.0. Each raw 125×45 window becomes 225 statistics. StandardScaler
fits training subjects 1–4 only; subject 5 calibrates, subject 6 selects, subjects 7–8 test.
The same test subjects were used in prior experiments: this is development follow-up evidence,
not a new external test. Models are 225→128→64→19 and 225→512→256→19, seeds 7, 19, 43.

The optional noise/offset/imputation tests act on **standardized features**, not raw signals.
Zero imputation is the training mean for that statistic. Labels are assumed unchanged.
Absolute FP32 and candidate task scores are reported so reference degradation remains visible.

## Fairness and limits

- `recipes`, `random`, `greedy`, `beam` all share an upper budget of eight attempts, including
  failures and sensitivity probes, and the same three common seed recipes. Exhausted search
  spaces may consume fewer attempts. Report counts and time alongside quality.
- `beam_clean` uses the same beam budget without stress selection. Stress testing happens
  after selection, with no test-driven reselection. It is an ablation, not the robust policy.
- Direct ORT dynamic/static baselines are the exact recipes in the pool; binary hashes are
  available. We do not credit the framework with gains already obtainable from those recipes.
- The objective minimizes file size with ≥10% reduction. Quality allows ≤1 percentage point
  loss in accuracy/macro F1 and ≤5 points per-class recall, separately on every scenario.
- All arm selections finish before test evaluation for a model. Selection does not use test
  results. No thresholds were changed after viewing outcomes.
- Test latency uses shuffled fresh processes, one ORT thread and three rounds of 100 warmup +
  1,000 measured calls. Loading/preprocessing are excluded; p50/p95 and every round are retained.
  Host frequency and scheduling are uncontrolled. No memory/energy benefit is inferred.
- macOS reuses the saved original models. Linux reproduction trains its own models under the
  same protocol: these are not identical binaries across platforms.
- Three-layer MLPs are a small search space. This is not evidence of beam-search scaling on
  large sensor transformers, novel quantization math, or real-world sensing robustness.

## Linux reproduction

[GitHub Actions run 47261665852](https://github.com/lab-ambient/kerneloom/actions/runs/47261665852)
completed the same frozen protocol. All 30 Linux arm selections chose dynamic INT8 and passed
the clean + three stress quality gates on test subjects. Three larger models in the beam arm
measured 43.7–46.0% lower p50 than optimized FP32; smaller models remained slower. These are
benefits of the matched direct INT8 recipe, not faster Kerneloom kernels or superior joint search.
Together the macOS and Linux records contain 60 model/arm configurations.
