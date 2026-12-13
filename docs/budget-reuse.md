# Reuse candidates when budgets change

`kerneloom reselect` applies new selection budgets to an existing completed run. It verifies candidate graph hashes and sizes, copies the verified candidates to a fresh output directory, retains failures, and writes a new decision report. It never rebuilds or retimes a graph. The source run is unchanged.

```sh
printf '%s\n' '{"max_accuracy_drop":0,"max_macro_f1_drop":0,"max_class_recall_drop":0}' > budgets.json
uv run kerneloom reselect --run artifacts/original --budgets budgets.json --out artifacts/reselected
```

Only selection budgets and objective may change. Recipes, data, quality-policy type and stress scenarios stay fixed. A new target device needs fresh measurements; cached latency is explicitly marked as reused. This is selection within the recorded candidate set, not a promise to reproduce a fresh adaptive search. It also cannot authenticate the truth of an operator-edited report: keep evidence in trusted storage.

## Real trained models, matched comparison

Four frozen CNN/TCN classifiers (seed 7) on public UCI HAR and DSADS, each under three predeclared budgets. Train/calibration/validation/test subjects remain separated. The model weights were not retrained or selected using these test results. Six fixed recipes, CPU, one thread, three timing rounds. Compared: full optimization for each policy, reselecting saved candidates, and manually applying the same chooser to saved metrics.

- All **12/12** selections matched both controls. Six selected a graph; six returned no feasible candidate. All six selected results passed the same independent labeled test policy.
- Full optimization for all policies built **72 candidates** in **8.517 s**. One initial optimization per model plus two reselects built **24 candidates** in **2.934 s** (2.866 s initial work + 0.068 s reselect). This is approximately **65.6% less workflow time** on this host, not faster inference.
- Individual reselect calls took **6.3–10.8 ms**, including hash verification and copying. These are descriptive observations, not latency confidence intervals or a capacity guarantee.
- The manual saved-metrics control reaches the same decisions. Kerneloom supplies a checked, packaged workflow; the selection rule is not an exclusive algorithm.

[Readable outcomes](../experiments/budget-reuse/results.json), [complete unabridged evidence](../experiments/budget-reuse/complete-results.json.gz), [frozen protocol and runner](../experiments/budget-reuse). The compressed archive preserves every original report, candidate failure, timing sample and sample fingerprint; the readable report omits repeated sample identifiers. Archive and uncompressed hashes are published.

## Reproduce

Prepare the existing real-data frozen fixtures following [sequence-model experiments](../experiments/sequence-models), retaining their public-data attribution and subject splits. The runner expects `artifacts/frozen-har-verified` and `artifacts/sequence-dsads-v1` as used in those experiments; exact graph/data hashes are in this report. Then, from the repository root:

```sh
uv run python experiments/sequence-models/prepare.py --dataset uci-har --out artifacts/frozen-har-verified
uv run python experiments/sequence-models/prepare.py --dataset dsads --out artifacts/sequence-dsads-v1
uv run python experiments/budget-reuse/run.py
```

The fresh `artifacts/budget-reuse-v1` directory must not exist. Preserve previous results before rerunning. No proprietary model API, new training run, GPU or paid compute was used.

## Limit the slowest observed round

For a size search that must stay within the reference latency in every measured round, set `timing_rounds` to at least 2 in the original run. Apply the following budgets in the settings or pass them to `reselect`.

```json
{"max_latency_ratio": 1.0, "max_round_latency_ratio": 1.0}
```

The first compares aggregate p50 latency. The second checks every candidate round's p50 against the same indexed baseline round. Missing or invalid rounds reject the comparison. The HTML report shows the worst ratio and its cap. This optional check can reject a useful candidate due to scheduling noise. Rounds were measured sequentially. These numbers do not guarantee a deadline, tail latency or phone performance.

In an exploratory [replay of all twelve archived CPU runs](../experiments/budget-reuse/round-guard.jsonl), six selected a smaller candidate without a latency limit. Four selected one under the median cap. The per-round cap made no additional changes on these data. Run `PYTHONPATH=src python experiments/budget-reuse/round_guard.py` to reproduce the comparison. The four models and three budgets reuse an existing study.
