# Exploratory INT8 follow-up

[Interpretation, every model and limitations](../../docs/layer-allocation.md). `protocol.json` was written locally before this run, not externally preregistered. The follow-up was designed after inspecting the original outcomes on the same benchmark.

From the repository root, prepare the previously documented [sequence-model fixtures](../sequence-models/) in `artifacts/frozen-har-verified` (HAR) and `artifacts/sequence-dsads-v1` (DSADS), then run:

```sh
uv run python experiments/layer-allocation-int8/run.py
```

The runner refuses an existing output directory. Preserve previous artifacts before running a new replication. `results.json` contains every frozen selection and held-out quality result, model/protocol hashes and paired timings. `complete-results.json.gz` preserves all candidate reports and test results, including failed probes. Raw data and model weights are not committed. Artifact paths in reports describe the original local run.

The original run's `precision_plan.fp32_exclusions` field contains allocation mappings for layerwise candidates; use `rank_assignment` for their meaning. Current code reports the correct empty exclusion list. This metadata correction does not change the graphs or measurements.
