# One configuration, separate selection and testing

`kerneloom workflow experiment.json` performs a read-only preflight. Add `--out artifacts/run-1` to search and then evaluate the selected candidate on the independent test split. Paths resolve relative to the configuration file, not the shell's working directory. The output directory must be new.

```json
{
  "version": 1,
  "model": "model.onnx",
  "calibration": "calibration.json",
  "validation": "validation.json",
  "test": "test.json",
  "settings": {"quality_policy": "classification", "objective": "size"},
  "validation_labels": "validation-labels.json",
  "test_labels": "test-labels.json",
  "classification_output": "logits"
}
```

For fidelity-only selection, omit both label files and `classification_output`, and use `quality_policy: fidelity`. Formats are the same as the existing optimize/evaluate commands. Unknown configuration keys fail. The workflow currently supports the standard fixed-shape CPU path, without an explicit stress-suite option; use the separate commands for stress experiments.

Before building candidates, preflight loads the backend, checks all three datasets and pairwise group/ID/input-content separation, and validates label IDs, batch lengths and class ranges. Test inputs and labels are checked for validity; test predictions are not computed until selection is frozen. Do not edit input files during a run. Preflight records hashes, split provenance and settings in `preflight.json`.

`run/report.json` retains candidate failures. `evaluation.json` contains the held-out result when a candidate is selected. `workflow.json` distinguishes `passed`, `failed`, and `not_run_no_selection`. A failed test does not trigger another selection. CLI exit code is 1 for failed held-out quality or no feasible selection; 2 means an input/runtime error. Runtime errors abort the new output directory; these are not completed experiments.

[Four-model functional comparison](../experiments/workflow-preflight/results.json): frozen HAR/DSADS CNN and TCN models selected the same candidates as the manual optimize/evaluate API, with identical task metrics; all four passed held-out quality. This verifies orchestration, not an optimization or developer-productivity advantage over Olive or a well-written ORT script.

## External adoption comparison — not yet run

Give independent developers the same frozen model, splits, budgets and reporting requirements. Randomize task order between this workflow and a documented ORT/Olive script with equally strict checks and cached candidates. Record setup time, time to a correct reproducible report, undetected split mistakes, support interventions and abandoned attempts. Publish scripts, dependency versions, all failures and participant consented observations. Do not infer user time savings from command counts. No external participant results are currently available.
