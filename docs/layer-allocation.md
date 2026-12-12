# Experimental per-layer compression allocation

The previous uniform factorization recipe uses the same retained-energy target for every supported layer. The new `layerwise` search can leave individual layers unchanged and combine measured per-layer assignments. With `layerwise_int8: true`, it applies static QDQ INT8 to each allocated graph. Every scored probe consumes the candidate budget, including failures. Selection uses validation data only. The search is a bounded heuristic, not a new SVD method or a global optimum.

Set these fields in a workflow configuration's `settings` (or `Settings` in the Python API):

```json
{"search_strategy":"layerwise", "layerwise_int8":true, "max_candidates":12,
 "factorization_energies":[0.9,0.99,0.999], "objective":"size"}
```

Keep representative calibration/validation/test splits and explicit quality budgets; see [the configured workflow](workflow.md). Omitted layers remain unchanged during factorization, but can still be quantized. `rank_assignment` records retained energy, not an INT8 exclusion list. `layerwise_random` supplies a seeded allocation control. Defaults remain unchanged; this is opt-in.

## Matched real-model experiment

Eight existing trained HAR/DSADS CNN/TCN models, seeds 7 and 19; the same models, splits, calibration count, threads, maximum 12 scored candidates and validation constraints in each arm. All arms share six direct controls; tuned ORT, uniform factorization and random allocation are explicit controls. Candidate count is matched, not wall-clock work: factorization profiling and graph construction cost extra. No training advantage is claimed.

First experiment, FP32 factorization: **no adaptive allocation candidate was selected**. [Original protocol and complete outcomes](../experiments/layer-allocation/). These negative results remain available.

The INT8 combination is an **exploratory follow-up designed after seeing those results**, on the same standard benchmark data. It is not independent confirmation or a new unseen cohort. Seven of eight selected layerwise candidates passed the held-out quality policy; DSADS TCN seed 19 failed. Among the six cases where both tuned ORT and layerwise passed, layerwise files were 9.99–49.52% smaller. Random allocation produced a smaller passing graph on HAR TCN seed 19. No universal latency or superiority claim follows.

| Model | Tuned ORT bytes / test | Uniform bytes / test | Random bytes / test | Layerwise INT8 bytes / test |
|---|---:|---:|---:|---:|
| HAR CNN 7 | 67,098 / pass | 36,012 / FAIL | 67,101 / pass | 34,316 / pass |
| HAR CNN 19 | 67,098 / pass | 35,557 / pass | 67,102 / pass | 33,870 / pass |
| HAR TCN 7 | 48,338 / pass | 48,340 / pass | 48,340 / pass | 43,510 / pass |
| HAR TCN 19 | 48,338 / pass | 31,192 / FAIL | 41,592 / pass | 43,501 / pass |
| DSADS CNN 7 | 80,662 / pass | 80,665 / pass | 80,665 / pass | 51,530 / pass |
| DSADS CNN 19 | 138,654 / pass | 138,654 / pass | 138,654 / pass | 74,006 / pass |
| DSADS TCN 7 | 57,810 / FAIL | 57,813 / pass | 57,813 / pass | 54,145 / pass |
| DSADS TCN 19 | 57,812 / FAIL | 57,812 / FAIL | 57,812 / FAIL | 54,548 / FAIL |

Quality budgets: at most 0.01 accuracy drop, 0.01 macro-F1 drop and 0.05 per-class recall drop against each FP32 reference. Selection is frozen before testing. A test failure is a rejected deployment candidate; do not rescue it by choosing another graph using the test set. The DSADS TCN seed 7 ORT failure cannot establish a valid same-quality size comparison. Original FP32 models themselves have limitations; preserving their quality does not establish clinical usefulness.

[Follow-up protocol, runner and raw results](../experiments/layer-allocation-int8/) include all candidate failures and independent paired latency rounds in `complete-results.json.gz` / `results.json`. Timings are one CPU machine, not target-device confirmation. Before adopting, repeat on new data and the intended device; compare with your own tuned ORT/Olive pipeline. No external developer effort or adoption advantage has been measured.

## Prospective new-dataset confirmation

The frozen MHEALTH study trains CNN/TCN seeds 43/73 with disjoint subjects. Only CNN 43 shows a passing size advantage: 49,820 versus 72,480 bytes (31.26%, or 22,660 bytes saved). Both TCN cases tie the same direct ORT controls; CNN 73 fails the held-out quality gate in every arm. Thus only one of four models supports additional size value. No retuning or test-based reselection was performed. [Protocol, complete outcomes and limitations](../experiments/independent-mhealth/). On the Galaxy S24 family CPU cloud panel, 0/4 met the combined quality, size and latency criteria. The smaller passing CNN was slower in four of five rounds. The two TCN comparisons used byte-identical graphs and still showed timing variation. [Device records and replay](https://github.com/lab-ambient/kerneloom/tree/main/experiments/independent-mhealth/device).
