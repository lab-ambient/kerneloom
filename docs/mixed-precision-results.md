# Mixed-precision search comparison

**The six DSADS MLPs did not establish an advantage for joint search over direct dynamic INT8.**
All search arms and failed outcomes are included below. This study measures the new capability;
implementing mixed precision is not itself proof of a better optimization algorithm.

Protocol: six previously trained models, five search arms per platform, at most eight candidates
per arm. All probes and failed builds count. Every robust arm uses the same clean + three stress
quality gates; `beam_clean` omits stress at selection and is tested under stress afterward.

The size objective requires ≥10% file reduction, ≤1 percentage point accuracy/macro-F1 loss
and ≤5 percentage points per-class recall loss in every scenario. **There is no latency gate**
in this protocol. Smaller candidates can be slower. Calibration uses subject 5, validation
subject 6, test subjects 7–8 (2,280 windows). These test subjects appeared in earlier studies;
this is not a fresh external test or validation on ORBIT hardware.

Input tests are noise σ=0.05, offset +0.10 in standardized feature units, and training-mean
imputation of five statistics for the first channel. They are not raw-sensor failure simulations.

## linux · x86_64

Python 3.12.16; ONNX Runtime 1.32.0.
Source implementation commit: `4239fe350e52ef8c3c1b52bc8cc55532e0555996`.

| Model | Search | Attempts | Search seconds | Selected | File reduction | Test quality | p50 / FP32 |
|---|---|---:|---:|---|---:|---|---:|
| mlp-128-64-seed-7 | recipes | 6 | 2.126 | dynamic_int8 | 73.11% | PASS | 1.082× |
| mlp-128-64-seed-7 | random | 8 | 2.699 | dynamic_int8 | 73.11% | PASS | 1.077× |
| mlp-128-64-seed-7 | greedy | 7 | 2.416 | dynamic_int8 | 73.11% | PASS | 1.079× |
| mlp-128-64-seed-7 | beam | 8 | 2.710 | dynamic_int8 | 73.11% | PASS | 1.104× |
| mlp-128-64-seed-7 | beam_clean | 8 | 0.757 | dynamic_int8 | 73.11% | PASS | 1.104× |
| mlp-128-64-seed-19 | recipes | 6 | 2.106 | dynamic_int8 | 73.11% | PASS | 1.108× |
| mlp-128-64-seed-19 | random | 8 | 2.725 | dynamic_int8 | 73.11% | PASS | 1.114× |
| mlp-128-64-seed-19 | greedy | 7 | 2.409 | dynamic_int8 | 73.11% | PASS | 1.105× |
| mlp-128-64-seed-19 | beam | 8 | 2.732 | dynamic_int8 | 73.11% | PASS | 1.095× |
| mlp-128-64-seed-19 | beam_clean | 8 | 0.754 | dynamic_int8 | 73.11% | PASS | 1.121× |
| mlp-128-64-seed-43 | recipes | 6 | 2.217 | dynamic_int8 | 73.11% | PASS | 1.086× |
| mlp-128-64-seed-43 | random | 8 | 2.675 | dynamic_int8 | 73.11% | PASS | 1.069× |
| mlp-128-64-seed-43 | greedy | 7 | 2.453 | dynamic_int8 | 73.11% | PASS | 1.076× |
| mlp-128-64-seed-43 | beam | 8 | 2.677 | dynamic_int8 | 73.11% | PASS | 1.046× |
| mlp-128-64-seed-43 | beam_clean | 8 | 0.851 | dynamic_int8 | 73.11% | PASS | 1.046× |
| mlp-512-256-seed-7 | recipes | 6 | 2.608 | dynamic_int8 | 74.54% | PASS | 0.539× |
| mlp-512-256-seed-7 | random | 8 | 3.397 | dynamic_int8 | 74.54% | PASS | 0.530× |
| mlp-512-256-seed-7 | greedy | 7 | 3.039 | dynamic_int8 | 74.54% | PASS | 0.547× |
| mlp-512-256-seed-7 | beam | 8 | 3.415 | dynamic_int8 | 74.54% | PASS | 0.540× |
| mlp-512-256-seed-7 | beam_clean | 8 | 1.215 | dynamic_int8 | 74.54% | PASS | 0.548× |
| mlp-512-256-seed-19 | recipes | 6 | 2.613 | dynamic_int8 | 74.54% | PASS | 0.549× |
| mlp-512-256-seed-19 | random | 8 | 3.390 | dynamic_int8 | 74.54% | PASS | 0.548× |
| mlp-512-256-seed-19 | greedy | 7 | 3.015 | dynamic_int8 | 74.54% | PASS | 0.541× |
| mlp-512-256-seed-19 | beam | 8 | 3.396 | dynamic_int8 | 74.54% | PASS | 0.554× |
| mlp-512-256-seed-19 | beam_clean | 8 | 1.256 | dynamic_int8 | 74.54% | PASS | 0.553× |
| mlp-512-256-seed-43 | recipes | 6 | 2.829 | dynamic_int8 | 74.54% | PASS | 0.540× |
| mlp-512-256-seed-43 | random | 8 | 3.389 | dynamic_int8 | 74.54% | PASS | 0.554× |
| mlp-512-256-seed-43 | greedy | 7 | 3.008 | dynamic_int8 | 74.54% | PASS | 0.554× |
| mlp-512-256-seed-43 | beam | 8 | 3.392 | dynamic_int8 | 74.54% | PASS | 0.563× |
| mlp-512-256-seed-43 | beam_clean | 8 | 1.088 | dynamic_int8 | 74.54% | PASS | 0.538× |

A ratio above 1 means **slower** than optimized ORT FP32. Search time includes preparation,
reference evaluation, quantization and candidate evaluation after dataset loading. Equal upper
budgets do not imply equal attempts or equal elapsed time; the legacy list and greedy path can exhaust early.

### Absolute task quality of beam selections

The FP32 model can itself lose accuracy under stress. Each cell shows FP32 → candidate accuracy.

| Model | Clean | Noise | Offset | Channel imputation |
|---|---:|---:|---:|---:|
| mlp-128-64-seed-7 | 84.61% → 84.61% | 84.65% → 84.65% | 84.39% → 84.34% | 84.43% → 84.43% |
| mlp-128-64-seed-19 | 85.31% → 85.26% | 85.35% → 85.35% | 85.00% → 85.04% | 85.57% → 85.57% |
| mlp-128-64-seed-43 | 86.23% → 86.23% | 86.14% → 86.10% | 85.39% → 85.44% | 86.10% → 86.14% |
| mlp-512-256-seed-7 | 86.27% → 86.23% | 86.18% → 86.14% | 86.14% → 86.10% | 86.36% → 86.32% |
| mlp-512-256-seed-19 | 86.14% → 86.10% | 86.32% → 86.23% | 86.54% → 86.49% | 86.27% → 86.27% |
| mlp-512-256-seed-43 | 85.09% → 85.18% | 85.31% → 85.31% | 85.61% → 85.66% | 85.44% → 85.39% |

### Matched direct ONNX Runtime recipes

These are the exact direct dynamic/static recipes inside the candidate pool. Identical selected
graphs are not a Kerneloom execution advantage. Timings of identical binaries can differ due to noise.

| Model | Direct recipe | Validation stress quality | Test stress quality | File reduction | p50 / FP32 |
|---|---|---|---|---:|---:|
| mlp-128-64-seed-7 | dynamic_int8 | PASS | PASS | 73.11% | 1.098× |
| mlp-128-64-seed-7 | static_stratified | PASS | PASS | 71.86% | 1.383× |
| mlp-128-64-seed-19 | dynamic_int8 | PASS | PASS | 73.11% | 1.119× |
| mlp-128-64-seed-19 | static_stratified | FAIL | PASS | 71.86% | 1.401× |
| mlp-128-64-seed-43 | dynamic_int8 | PASS | PASS | 73.11% | 1.056× |
| mlp-128-64-seed-43 | static_stratified | PASS | PASS | 71.86% | 1.338× |
| mlp-512-256-seed-7 | dynamic_int8 | PASS | PASS | 74.54% | 0.545× |
| mlp-512-256-seed-7 | static_stratified | PASS | PASS | 74.06% | 0.695× |
| mlp-512-256-seed-19 | dynamic_int8 | PASS | PASS | 74.54% | 0.563× |
| mlp-512-256-seed-19 | static_stratified | PASS | PASS | 74.06% | 0.724× |
| mlp-512-256-seed-43 | dynamic_int8 | PASS | PASS | 74.54% | 0.551× |
| mlp-512-256-seed-43 | static_stratified | PASS | PASS | 74.06% | 0.714× |

[All candidate records](../experiments/mixed-precision/results-linux.json) · [Complete raw records, gzip](../experiments/mixed-precision/raw-linux.json.gz)

## macos · arm64

Python 3.12.13; ONNX Runtime 1.32.0.
Source implementation commit: `24eea13b85346a906e6a3868d8bdf644dafcf13d`.

| Model | Search | Attempts | Search seconds | Selected | File reduction | Test quality | p50 / FP32 |
|---|---|---:|---:|---|---:|---|---:|
| mlp-128-64-seed-7 | recipes | 6 | 0.993 | dynamic_int8 | 73.11% | PASS | 1.191× |
| mlp-128-64-seed-7 | random | 8 | 1.308 | dynamic_int8 | 73.11% | PASS | 1.200× |
| mlp-128-64-seed-7 | greedy | 7 | 1.130 | dynamic_int8 | 73.11% | PASS | 1.200× |
| mlp-128-64-seed-7 | beam | 8 | 1.257 | dynamic_int8 | 73.11% | PASS | 1.182× |
| mlp-128-64-seed-7 | beam_clean | 8 | 0.386 | dynamic_int8 | 73.11% | PASS | 1.191× |
| mlp-128-64-seed-19 | recipes | 6 | 0.996 | dynamic_int8 | 73.11% | PASS | 1.228× |
| mlp-128-64-seed-19 | random | 8 | 1.269 | dynamic_int8 | 73.11% | PASS | 1.202× |
| mlp-128-64-seed-19 | greedy | 7 | 1.119 | dynamic_int8 | 73.11% | PASS | 1.193× |
| mlp-128-64-seed-19 | beam | 8 | 1.260 | dynamic_int8 | 73.11% | PASS | 1.211× |
| mlp-128-64-seed-19 | beam_clean | 8 | 0.396 | dynamic_int8 | 73.11% | PASS | 1.211× |
| mlp-128-64-seed-43 | recipes | 6 | 1.048 | dynamic_int8 | 73.11% | PASS | 1.198× |
| mlp-128-64-seed-43 | random | 8 | 1.288 | dynamic_int8 | 73.11% | PASS | 1.207× |
| mlp-128-64-seed-43 | greedy | 7 | 1.108 | dynamic_int8 | 73.11% | PASS | 1.194× |
| mlp-128-64-seed-43 | beam | 8 | 1.328 | dynamic_int8 | 73.11% | PASS | 1.198× |
| mlp-128-64-seed-43 | beam_clean | 8 | 0.401 | dynamic_int8 | 73.11% | PASS | 1.198× |
| mlp-512-256-seed-7 | recipes | 6 | 1.253 | dynamic_int8 | 74.54% | PASS | 1.152× |
| mlp-512-256-seed-7 | random | 8 | 1.620 | dynamic_int8 | 74.54% | PASS | 1.193× |
| mlp-512-256-seed-7 | greedy | 7 | 1.333 | dynamic_int8 | 74.54% | PASS | 1.181× |
| mlp-512-256-seed-7 | beam | 8 | 1.574 | dynamic_int8 | 74.54% | PASS | 1.158× |
| mlp-512-256-seed-7 | beam_clean | 8 | 0.546 | dynamic_int8 | 74.54% | PASS | 1.164× |
| mlp-512-256-seed-19 | recipes | 6 | 1.250 | dynamic_int8 | 74.54% | PASS | 1.180× |
| mlp-512-256-seed-19 | random | 8 | 1.629 | dynamic_int8 | 74.54% | PASS | 1.174× |
| mlp-512-256-seed-19 | greedy | 7 | 1.421 | dynamic_int8 | 74.54% | PASS | 1.186× |
| mlp-512-256-seed-19 | beam | 8 | 1.679 | dynamic_int8 | 74.54% | PASS | 1.175× |
| mlp-512-256-seed-19 | beam_clean | 8 | 0.559 | dynamic_int8 | 74.54% | PASS | 1.163× |
| mlp-512-256-seed-43 | recipes | 6 | 1.184 | dynamic_int8 | 74.54% | PASS | 1.218× |
| mlp-512-256-seed-43 | random | 8 | 1.586 | dynamic_int8 | 74.54% | PASS | 1.236× |
| mlp-512-256-seed-43 | greedy | 7 | 1.353 | dynamic_int8 | 74.54% | PASS | 1.236× |
| mlp-512-256-seed-43 | beam | 8 | 1.722 | dynamic_int8 | 74.54% | PASS | 1.188× |
| mlp-512-256-seed-43 | beam_clean | 8 | 0.596 | dynamic_int8 | 74.54% | PASS | 1.200× |

A ratio above 1 means **slower** than optimized ORT FP32. Search time includes preparation,
reference evaluation, quantization and candidate evaluation after dataset loading. Equal upper
budgets do not imply equal attempts or equal elapsed time; the legacy list and greedy path can exhaust early.

### Absolute task quality of beam selections

The FP32 model can itself lose accuracy under stress. Each cell shows FP32 → candidate accuracy.

| Model | Clean | Noise | Offset | Channel imputation |
|---|---:|---:|---:|---:|
| mlp-128-64-seed-7 | 84.69% → 84.65% | 84.74% → 84.74% | 84.30% → 84.34% | 84.39% → 84.43% |
| mlp-128-64-seed-19 | 85.31% → 85.26% | 85.35% → 85.35% | 85.00% → 85.04% | 85.57% → 85.57% |
| mlp-128-64-seed-43 | 86.23% → 86.23% | 86.14% → 86.10% | 85.39% → 85.44% | 86.10% → 86.14% |
| mlp-512-256-seed-7 | 86.27% → 86.32% | 86.36% → 86.36% | 86.49% → 86.45% | 86.58% → 86.58% |
| mlp-512-256-seed-19 | 86.23% → 86.36% | 86.45% → 86.54% | 86.49% → 86.62% | 86.23% → 86.32% |
| mlp-512-256-seed-43 | 84.74% → 84.69% | 84.78% → 84.78% | 85.31% → 85.31% | 85.00% → 84.96% |

### Matched direct ONNX Runtime recipes

These are the exact direct dynamic/static recipes inside the candidate pool. Identical selected
graphs are not a Kerneloom execution advantage. Timings of identical binaries can differ due to noise.

| Model | Direct recipe | Validation stress quality | Test stress quality | File reduction | p50 / FP32 |
|---|---|---|---|---:|---:|
| mlp-128-64-seed-7 | dynamic_int8 | PASS | PASS | 73.11% | 1.209× |
| mlp-128-64-seed-7 | static_stratified | FAIL | PASS | 71.86% | 1.113× |
| mlp-128-64-seed-19 | dynamic_int8 | PASS | PASS | 73.11% | 1.202× |
| mlp-128-64-seed-19 | static_stratified | FAIL | PASS | 71.86% | 1.132× |
| mlp-128-64-seed-43 | dynamic_int8 | PASS | PASS | 73.11% | 1.190× |
| mlp-128-64-seed-43 | static_stratified | PASS | PASS | 71.86% | 1.121× |
| mlp-512-256-seed-7 | dynamic_int8 | PASS | PASS | 74.54% | 1.164× |
| mlp-512-256-seed-7 | static_stratified | PASS | PASS | 74.06% | 1.345× |
| mlp-512-256-seed-19 | dynamic_int8 | PASS | PASS | 74.54% | 1.169× |
| mlp-512-256-seed-19 | static_stratified | PASS | PASS | 74.06% | 1.343× |
| mlp-512-256-seed-43 | dynamic_int8 | PASS | PASS | 74.54% | 1.182× |
| mlp-512-256-seed-43 | static_stratified | PASS | PASS | 74.06% | 1.388× |

[All candidate records](../experiments/mixed-precision/results-macos.json) · [Complete raw records, gzip](../experiments/mixed-precision/raw-macos.json.gz)

## What the evidence supports

- Joint INT8/FP32 assignments, deterministic stress evaluation and saved-policy holdout checks are implemented.
- A separate engineered three-branch regression test requires preserving two sensitive branches together;
  single-node restores fail its fidelity gate while the joint restore passes on separate inputs and halves file size.
  This is a software mechanism test, **not a real-data performance result**.
- In this DSADS study, direct dynamic INT8 already meets the declared task gates. Search cannot earn
  credit for its existing benefits. No reduction in necessary training compute, RAM or energy was established.
- The small three-layer MLP search space is insufficient to validate search efficiency on deep sensor encoders.
  New trained encoders, independent subjects/devices and repeated seeds are needed before a research superiority claim.

## Reproduction and limitations

[Protocol, commands and data provenance](../experiments/mixed-precision/README.md). The source
dataset is UCI Daily and Sports Activities, CC BY 4.0, Billur Barshan and Kerem Altun;
DOI [10.24432/C5C59F](https://doi.org/10.24432/C5C59F). No pretrained weights are redistributed.

Test timing uses fresh processes, one ORT CPU thread, shuffled path order, three rounds with
100 warmup and 1,000 measured invocations each. p50 is the median of round p50s. CPU frequency
and scheduling are uncontrolled; these are local measurements, not a statistical speedup guarantee.
Linux reproduction retrains its references with the original fixed protocol, so cross-platform rows
are not execution of identical model binaries. All labels are assumed unchanged by the declared perturbations.
The source models were not trained for missing sensors; preserving their predictions is not a robustness proof.
