# Trained sensor-sequence compression study

Twelve frozen models: two datasets × CNN / residual TCN / compact attention × seeds 7 and 19.
These networks consume sensor windows directly, without the earlier studies' hand-engineered
features. They are small, original experimental baselines, **not pretrained foundation encoders
or reproductions of a named state-of-the-art architecture**. Every model, outcome and failed
budget belongs in the evidence.

[Full comparison](../../docs/sequence-results.md) · [Structural optimizer](../../docs/structural-compression.md)

## Reproduce with no training or PyTorch installation

```sh
uv sync --locked
uv run python experiments/sequence-models/prepare.py \
  --dataset uci-har --out artifacts/frozen-har
uv run python experiments/sequence-models/run.py \
  --source artifacts/frozen-har --out artifacts/sequence-har-study

uv run python experiments/sequence-models/prepare.py \
  --dataset dsads --out artifacts/frozen-dsads
uv run python experiments/sequence-models/run.py \
  --source artifacts/frozen-dsads --out artifacts/sequence-dsads-study
```

Preparation downloads the pinned UCI archives (~58 MB HAR, ~163 MB DSADS), uses the saved
training normalization and verifies every split's aggregate input fingerprints. The checked-in
ONNX files are the exact frozen model binaries; no retraining is needed for Linux reproduction.
The `reproduce-sequence-models` workflow runs this same path. Use fresh output directories.

The same frozen data can also exercise `kerneloom optimize` directly. The provided models
output `[1, classes]` **logits**, not Ambit's `values`/`valid` contract; a deployment needs an
explicit validity adapter before `export-ambit`. No missing-modality semantics are inferred.

## Frozen protocols

- [Training protocol](protocol.json), committed in `a0b1f1b`: 12 epochs, AdamW, CPU, two threads,
  fixed architectures and seeds; no early stopping or best-seed selection.
- [Optimization protocol](optimization-protocol.json) and [stress suite](stress.json), committed
  in `6ec8b4e` before test-output evaluation in this iteration.
- Only HAR seed-7 validation outputs at weighted energy 0.99 were inspected in the preceding
  pilot. This is disclosed in the protocol. All model/arm selections for a dataset finish
  before any final-test outputs in that study are evaluated. `selections.json` is hashed.
- Test subjects appeared in earlier feature-classifier studies. Subject separation is enforced,
  but this is **not a new external cohort**. No test-driven reselection or threshold changes.

Each arm attempts at most 12 candidates. Six are common: dynamic INT8, FP16 storage, S8/S8
MinMax, U8/S8 MinMax, S8/S8 Entropy and S8/S8 Percentile 99.99. Direct ORT receives six additional
calibration/dtype/range settings. Ordinary SVD and weighted SVD receive six structural candidates:
three energy levels × FP32 / INT8 factors. All quantization uses ORT. The structural rewrite
is implemented in Kerneloom; the whitening/SVD mathematics has prior art.

Quality gates apply to clean inputs and each of three fixed perturbations separately: at most
1 percentage point accuracy and macro-F1 loss, 5 points per-class recall loss, and an absolute
75% accuracy floor. Selection also requires ≥10% smaller files and ≥5% lower p50 than FP32,
then minimizes measured p50. All failed candidates are retained. A failed arm falls back to
FP32; this is an explicit comparison reference, **not a claim that FP32 itself passes the floor**.

A strict improvement over tuned ORT requires passing independent quality gates, ≥10% smaller
files and >1.05× speedup in **every** paired test-timing round against the tuned ORT deployment
(its validation-selected graph or FP32 fallback). All continuous metrics are reported as well.
The input stress suite uses standardized noise σ=0.03, gain 1.05 and first-channel training-mean
imputation. Label invariance is assumed; the original FP32 model may already fail under channel loss.

Timing uses one ORT CPU thread, all paths in one fresh worker process, five shuffled/interleaved
rounds of 100 warmups + 1,000 invocations each. It excludes loading, preprocessing and training.
Equal candidate caps do not imply equal search cost; profiling and matrix factorization costs
are recorded. CPU frequency and scheduling remain uncontrolled. A positive macOS case was
remeasured in a separate process as a confirmation; the selected graph and thresholds stayed fixed.

## Model and data provenance

| Dataset | Input | Classes | Training / calibration / validation / test |
|---|---|---:|---|
| UCI HAR | `[1, 9, 128]` | 6 | Remaining official train subjects / 25–27 / 28–30 / official test subjects |
| DSADS | `[1, 45, 125]` | 19 | Subjects 1–4 / 5 / 6 / 7–8 |

Per-channel mean and standard deviation are fitted on training windows only. HAR uses the
archive's body acceleration, gyroscope and total acceleration windows, which were already
filtered and segmented upstream. DSADS uses the original provided 125×45 segments. No 561- or
225-feature vector is used. Exact normalization arrays and checkpoint hashes are included.

- **UCI HAR:** Jorge Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto and Xavier Parra
  (2013), [DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K), CC BY 4.0.
- **DSADS:** Billur Barshan and Kerem Altun (2010),
  [DOI 10.24432/C5C59F](https://doi.org/10.24432/C5C59F), CC BY 4.0.

These original trained weights and code use this repository's Apache-2.0 license. The source
data retains CC BY 4.0; this attribution describes the normalization/training modifications.
No raw dataset or third-party checkpoint is redistributed. The manifests preserve training
losses, durations, architecture names and exact export-equivalence checks.

To reproduce training rather than reuse the frozen binaries:

```sh
uv run --with-requirements experiments/sequence-models/requirements.txt \
  python experiments/sequence-models/train.py --dataset uci-har --out artifacts/retrained-har
```

Replace the dataset/output for DSADS. PyTorch is an experiment-only dependency. Newly trained
models may differ across library versions and hosts; they are a separate result, not the
same-binary reproduction provided by `prepare.py`.

## Published platform records

All 24 model/platform cases and all 72 arm outcomes are included. The matched Linux run uses
[GitHub Actions run 47265277195](https://github.com/lab-ambient/kerneloom/actions/runs/47265277195).
Each `results-*.json` links a lossless `raw-*.json.gz` with compressed and uncompressed SHA-256.
`summarize.py` derives the documentation and website data from these records. No raw failed
candidate or test outcome is removed from the compressed evidence.
