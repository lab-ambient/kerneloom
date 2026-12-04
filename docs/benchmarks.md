# Benchmark results: speed, size and accuracy

See also the [DSADS deployment study: file-size and CPU latency results across six models on two platforms](deployment-results.md). This page reports the UCI HAR classifier benchmarks.

**Does Kerneloom beat direct ONNX Runtime on speed? Not in these experiments.** Both runs compare scikit-learn, optimized ORT FP32, direct ORT INT8 and Kerneloom's selection on 2,947 held-out UCI HAR examples. Kerneloom uses ORT's quantizers and execution backend.

The observed advantage over scikit-learn comes from executing an exported model with ORT. It is **not evidence of a faster Kerneloom quantization algorithm**. The tables below show both baselines so the comparison is explicit.

Recorded December 3, 2026 · 2,947 test examples · trained 561 → 64 → 32 → 6 MLP · one CPU thread.

## Results at a glance

| Finding | macOS ARM64 | Ubuntu x86_64 |
|---|---|---|
| ORT FP32 p50 | 0.004333 ms | 0.006650 ms |
| Selected candidate p50 | No selection | 0.009184 ms |
| Kerneloom decision | No candidate passes; retain reference | Select static INT8 with first linear layer excluded |
| Faster than direct ORT FP32? | No optimized candidate selected | No; selected model takes 38.1% longer |
| Smaller selected model? | No selection | 3.0% smaller |
| Best measured latency among tested paths | ORT FP32 | ORT FP32 |

**How to read speedup:** baseline p50 ÷ row p50. Above 1× means faster; below 1× means slower. Times are milliseconds; lower is better. Size reduction compares serialized ONNX graph bytes with ORT FP32, not RAM. All comparison rows remain visible whether or not they pass selection.

## macOS ARM64: measured results

| Execution path | Test accuracy | Macro F1 | ONNX bytes | p50 ms | p95 ms | Speedup vs sklearn | Speedup vs ORT FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| scikit-learn FP32 | 91.822% | 0.917485 | n/a | 0.021167 | 0.023709 | 1.00× | 0.20× |
| ORT FP32 | 91.822% | 0.917485 | 153,496 | 0.004333 | 0.004542 | 4.89× | 1.00× |
| Direct ORT dynamic INT8 | 91.856% | 0.917767 | 40,963 | 0.005042 | 0.005292 | 4.20× | 0.86× |
| Direct ORT static INT8 | 91.924% | 0.918523 | 42,344 | 0.004875 | 0.005334 | 4.34× | 0.89× |

Kerneloom returns **no_feasible_candidate** on this run. The retained FP32 reference is the measured ORT FP32 row; it is not relabeled as a new Kerneloom speedup.

<div class="benchmark-chart" tabindex="0" role="region" aria-label="macOS ARM64 latency chart"><img src="/kerneloom/data/macos-arm64-latency.svg" alt="macOS ARM64 p50 latency. ORT FP32 is the fastest measured path. Exact values appear in the preceding table." width="900" height="332" /></div>

### macOS ARM64: every candidate decision

Default limits: worst validation relative L2 ≤ 0.1; minimum cosine ≥ 0.99; exact discrete outputs. These limits were declared before the held-out test.

| Candidate | Bytes | Worst relative L2 | Minimum cosine | Quality gate | Selection |
|---|---:|---:|---:|---|---|
| dynamic_int8 | 40,963 | 0.159406 | 0.987218 | Fail | Not selected |
| static_random | 42,344 | 0.140398 | 0.990100 | Fail | Not selected |
| static_stratified | 42,353 | 0.205265 | 0.979044 | Fail | Not selected |
| static_exclude_0 | 148,897 | 0.125774 | 0.992397 | Fail | Not selected |
| static_exclude_1 | 47,516 | 0.153612 | 0.988421 | Fail | Not selected |
| static_exclude_2 | 42,080 | 0.130266 | 0.992205 | Fail | Not selected |

**Environment:** macOS-27.2.1-arm64-arm-64bit; Python 3.12.13; ONNX Runtime 1.32.0; NumPy 2.5.5; scikit-learn 1.8.0. CPU model was not captured in the original record, so no processor-specific performance claim is made.

[Download macOS ARM64 raw JSON](/kerneloom/data/results.json) · [Source record](https://github.com/lab-ambient/kerneloom/blob/main/experiments/uci-har/results.json)

SHA-256: <code>6cb9cc23c7d2e30977a2045f2b3cc6c234cb640501b95447c97748a2d60da618</code>. JSON includes five timing rounds, confusion matrices, per-class metrics, model hashes, subject splits, environment and all candidate decisions.

## Ubuntu x86_64: measured results

| Execution path | Test accuracy | Macro F1 | ONNX bytes | p50 ms | p95 ms | Speedup vs sklearn | Speedup vs ORT FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| scikit-learn FP32 | 91.788% | 0.917022 | n/a | 0.037907 | 0.042416 | 1.00× | 0.18× |
| ORT FP32 | 91.788% | 0.917022 | 153,496 | 0.006650 | 0.006951 | 5.70× | 1.00× |
| Direct ORT dynamic INT8 | 91.924% | 0.918427 | 40,963 | 0.007662 | 0.008042 | 4.95× | 0.87× |
| Direct ORT static INT8 | 91.754% | 0.916767 | 42,344 | 0.009665 | 0.010045 | 3.92× | 0.69× |
| Kerneloom selected (ORT) | 91.958% | 0.918741 | 148,897 | 0.009184 | 0.009555 | 4.13× | 0.72× |

Selected recipe: **static_exclude_0**, optimizing **size**. It is 3.00% smaller, but 38.1% slower than ORT FP32. Its 4.13× ratio against scikit-learn is a backend/API comparison, not a gain over ORT.

<div class="benchmark-chart" tabindex="0" role="region" aria-label="Ubuntu x86_64 latency chart"><img src="/kerneloom/data/linux-x86_64-latency.svg" alt="Ubuntu x86_64 p50 latency. ORT FP32 is the fastest measured path. Exact values appear in the preceding table." width="900" height="390" /></div>

### Ubuntu x86_64: every candidate decision

Default limits: worst validation relative L2 ≤ 0.1; minimum cosine ≥ 0.99; exact discrete outputs. These limits were declared before the held-out test.

| Candidate | Bytes | Worst relative L2 | Minimum cosine | Quality gate | Selection |
|---|---:|---:|---:|---|---|
| dynamic_int8 | 40,963 | 0.152746 | 0.989091 | Fail | Not selected |
| static_random | 42,344 | 0.209251 | 0.978098 | Fail | Not selected |
| static_stratified | 42,353 | 0.164635 | 0.986536 | Fail | Not selected |
| static_exclude_0 | 148,897 | 0.092373 | 0.996203 | Pass | Selected |
| static_exclude_1 | 47,516 | 0.140814 | 0.990411 | Fail | Not selected |
| static_exclude_2 | 42,080 | 0.112997 | 0.993621 | Fail | Not selected |

**Environment:** Linux-7.0.0-1020-azure-x86_64-with-glibc2.43; Python 3.12.16; ONNX Runtime 1.32.0; NumPy 2.5.5; scikit-learn 1.8.0. CPU model was not captured in the original record, so no processor-specific performance claim is made.

[Download Ubuntu x86_64 raw JSON](/kerneloom/data/results-linux-x86_64.json) · [Source record](https://github.com/lab-ambient/kerneloom/blob/main/experiments/uci-har/results-linux-x86_64.json)

SHA-256: <code>2d0e55cd2a295433b1cde855cb4622961f62e591e29d4272f5fd2f45ca0b0e0a</code>. JSON includes five timing rounds, confusion matrices, per-class metrics, model hashes, subject splits, environment and all candidate decisions.

## What we can and cannot claim

- **Measured:** on this workload, ORT FP32 has 4.89× / 5.70× p50 speedup ratios than the scikit-learn API on macOS / Linux respectively. The source and converted FP32 predictions were checked for agreement. This measures the backend/API path, not a Kerneloom algorithm.
- **Measured:** directly quantized graphs are roughly 72–73% smaller, but slower than ORT FP32 here. They do not automatically satisfy the numerical quality gate.
- **Kerneloom's demonstrated capability:** reproducible candidate generation, explicit acceptance constraints, held-out task evaluation, and recorded reasons for rejection. Matched direct-ORT and Kerneloom recipes produced identical graph hashes in the macOS run.
- **Not demonstrated:** superiority over OpenVINO, TensorRT, TFLite or ExecuTorch; those systems were not benchmarked. No general device speedup, memory/energy saving, foundation-model quality or statistically significant accuracy gain is claimed.

## Reproduce these experiments

From a fresh checkout with Python 3.12 and uv:

~~~sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked
uv run --with-requirements experiments/uci-har/requirements.txt \
  python experiments/uci-har/run.py --out artifacts/uci-har-run
~~~

The first run downloads about 58 MB from UCI and verifies a pinned checksum. It trains the reference, exports ONNX, builds candidates and writes results.json. Use a fresh output directory. No GPU or paid compute is required.

Training / calibration / validation / official test contain 5,066 / 1,177 / 1,109 / 2,947 examples, with mutually exclusive subjects. The model uses 40 fixed training epochs and records a convergence warning; it is a modest baseline, not a fully tuned activity classifier. Seed 42 is fixed but training is not bitwise reproducible across platforms.

Timing: single CPU thread, batch 1, 100 warmup calls then 1,000 measured calls per round, five rounds with seeded shuffled backend order. Tables report the median of the five p50/p95 values. Loading and extraction of the 561 features are excluded. All ORT models receive standard runtime graph optimizations. These microsecond API timings share a process; CPU frequency and competing load are uncontrolled. There are no confidence intervals, and one seed does not establish statistical significance.

[Experiment source and full protocol](https://github.com/lab-ambient/kerneloom/tree/main/experiments/uci-har) · [Successful Ubuntu reproduction](https://github.com/lab-ambient/kerneloom/actions/runs/47236541567) · [Metric definitions and methodology](benchmark-methodology.md)

Data: [UCI HAR, DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K), CC BY 4.0. Dataset credit: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013).

This page, tables and charts are generated directly from the two committed JSON records during the website build. The records are preserved; a website build does not rerun or improve an experiment.
