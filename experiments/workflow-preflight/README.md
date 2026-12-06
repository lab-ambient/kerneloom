# Workflow functional parity

Run `.venv/bin/python experiments/workflow-preflight/run.py` after preparing the frozen HAR/DSADS files required by [budget reuse](../budget-reuse/README.md). A fresh `artifacts/workflow-preflight-v1` directory is required. Same four models, seed 7, fixed recipe search, classification/size settings and the first preregistered budget from that study; no retraining or new quality thresholds. Controls use the same current optimize/evaluate APIs with identical data and settings.

All four selections and held-out task metric objects matched. All four passed test quality. The gzip archive contains complete reports and split/hash provenance, including unsuccessful candidates. Wall-time and human usability superiority were not measured. Input data/model artifacts are supplied separately; no weights are committed. See [workflow documentation](../../docs/workflow.md) for the unrun external developer comparison.
