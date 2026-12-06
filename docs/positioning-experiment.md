# Decision integrity under declared budgets

## Question and scope

Does candidate selection honor predeclared quality/size constraints and preserve refusals and holdout provenance?

**Engineering experiment with synthetic inputs.** Seeded untrained fixtures; software decision experiment, not sensor accuracy, external adoption or speed superiority. Latency is recorded but not used as an acceptance gate.

## Recorded result

15/15 decisions matched an independent constraint oracle across five synthetic graph families and three policies. 5 runs selected a graph; 10 returned no feasible candidate. All 5 selected graphs passed held-out fidelity checks, and all 5 attempts to reuse validation data were rejected.

The runs retained 87 candidate attempts. The deliberately ungated smallest-file control violated a declared quality or size constraint in 12/15 decisions. This is an ablation of constraint checking on the same candidate set, not a comparison with a configured ORT or Olive workflow. The exact-fidelity and 99% size-reduction policies are deliberately restrictive boundary cases.

| Graph | Policy | Selected | Oracle agreement | Ungated violates budget |
|---|---|---|---|---|
| mlp | normal | dynamic_int8 | True | False |
| mlp | exact | none | True | True |
| mlp | size99 | none | True | True |
| conv | normal | fp16_storage | True | True |
| conv | exact | none | True | True |
| conv | size99 | none | True | True |
| tcn | normal | dynamic_int8 | True | True |
| tcn | exact | none | True | True |
| tcn | size99 | none | True | True |
| lstm | normal | dynamic_int8 | True | False |
| lstm | exact | none | True | True |
| lstm | size99 | none | True | True |
| attention | normal | dynamic_int8 | True | False |
| attention | exact | none | True | True |
| attention | size99 | none | True | True |

## Protocol and provenance

The protocol was committed locally before the first execution. This is an internally frozen protocol, not an external preregistration or independent replication. Results were recorded on macOS-27.2.1-arm64-arm-64bit. The final run used source commit `fe0b3e9e631d67811bbda9e1c32c570fafe36ae4` and protocol SHA-256 `1c4e80665c0a74cd611184b8839a72191380822359a38ec75f2659faaee5a38c`.

The committed report includes every declared case and failure. The first completed run is retained as `prior-results.json`; the final run follows runner formatting and recording hardening. Neither run is selected for better metrics. Where a preflight setup failed, `PILOT.md` and `pilot-results.json` retain the failure and explain the correction. Production implementation and acceptance thresholds were not changed to obtain these results.

- [Frozen protocol](../experiments/decision-audit/protocol.json)
- [Complete final records](../experiments/decision-audit/results.json)
- [First completed records](../experiments/decision-audit/prior-results.json)
- [Executable experiment](../experiments/decision-audit/run.py)

## Reproduce

Run from the repository root. Use a fresh output directory; the script refuses to overwrite an earlier run. Dependencies and native prerequisites are documented in the project README. No private data or paid service is required.

```sh
uv sync --locked --group dev
uv run python experiments/decision-audit/run.py --out artifacts/decision-audit-new
```

## Interpretation

These observations support the implemented workflow within the stated cases. They do not measure external user adoption, integration time saved, production reliability or overall superiority. Existing public-data studies and their negative outcomes remain separate evidence; this experiment does not replace or relabel them.
