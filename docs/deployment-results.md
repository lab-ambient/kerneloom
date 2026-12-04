# Deployment results: smaller files, measured CPU gains


<div class="result-highlights">
<p><strong class="result-best">74.5% smaller</strong><br>ONNX files · all three larger Linux models</p>
<p><strong class="result-best">21.4% lower latency</strong><br>Best observed p50 · Linux 512→256, seed 19</p>
<p><strong class="result-best">6/6 unchanged accuracy</strong><br>ARM storage models · 5/6 latency budgets pass</p>
</div>

Compared with optimized ORT FP32 on the same platform. The three larger Linux models measured 9.5–21.4% lower p50; the highlighted maximum is one observed run, not a universal guarantee. **Red bold highlights measured gains; summary-table highlights require both independent task and resource budgets to pass.** Exact equivalents made with direct recipes can achieve the same results.

## Linux x86_64: INT8 gains on the larger models

The same fixed protocol was reproduced in [GitHub Actions](https://github.com/lab-ambient/kerneloom/actions/runs/47245807625). Three 225→512→256→19 models selected dynamic INT8: **74.5% smaller files and 9.5–21.4% lower p50 latency than optimized ORT FP32** in the storage-inclusive protocol. All three passed the declared independent task and resource budgets. Accuracy changes were 0, +0.132 and −0.044 percentage points for seeds 7/19/43. These are per-model results on one hosted runner, not a confidence interval or a guarantee across devices.

Two smaller models selected FP16 storage and passed independent confirmation; the third returned **no feasible candidate** because validation timing exceeded the budget. That refusal stays in the results even though a subsequent direct-storage measurement was within budget. Selection is not changed after seeing test results.

Direct ORT dynamic INT8 produces the same graph as the selected INT8 recipe. **The speedup is over ORT FP32, not over an equivalent direct INT8 call.** Kerneloom's added value is comparing recipes and enforcing explicit deployment budgets. The ARM results below choose a different representation because INT8 did not meet that device's latency budget.

| Model / seed | Selection | File reduction | Test accuracy before → after | FP32 p50 ms | Selected p50 ms | Speedup vs FP32 | Independent budget |
|---|---|---:|---|---:|---:|---:|---|
| 128→64 / 7 | fp16_storage | <strong class="result-best">49.29%</strong> | 84.605% → 84.605% | 0.006451 | 0.006042 | <strong class="result-best">1.07×</strong> | Pass |
| 128→64 / 19 | fp16_storage | <strong class="result-best">49.29%</strong> | 85.307% → 85.307% | 0.006157 | 0.006255 | <strong class="result-best">0.98×</strong> | Pass |
| 128→64 / 43 | No feasible candidate | — | 86.228% → — | 0.006290 | — | — | Not selected |
| 512→256 / 7 | dynamic_int8 | <strong class="result-best">74.54%</strong> | 86.447% → 86.447% | 0.013021 | 0.011782 | <strong class="result-best">1.11×</strong> | Pass |
| 512→256 / 19 | dynamic_int8 | <strong class="result-best">74.54%</strong> | 86.404% → 86.535% | 0.014633 | 0.011495 | <strong class="result-best">1.27×</strong> | Pass |
| 512→256 / 43 | dynamic_int8 | <strong class="result-best">74.54%</strong> | 84.912% → 84.868% | 0.013335 | 0.011430 | <strong class="result-best">1.17×</strong> | Pass |

The Linux run trained its own references from the same data, split, seeds and epoch count; floating-point/library differences mean its weights and scores are not identical to the macOS run. It is a protocol reproduction, not a same-binary cross-device comparison. The first INT8-only search already selected all three larger models; storage adds useful coverage for smaller models. The hosted runner's CPU model was not captured (the platform processor string was empty). Environment: Linux-7.0.0-1020-azure-x86_64-with-glibc2.43, Python 3.12.16, ORT 1.32.0. No CPU-model-specific claim is made.

## macOS ARM: half the file, FP32 compute

**49.3–49.8% smaller ONNX files, unchanged test accuracy in 6/6 models.** Kerneloom selected FP16 weight storage with FP32 compute for all six trained sensor classifiers. 5/6 independent measurements met the declared ≤5% latency-regression budget; one missed it at 5.2%. This is a deployment-file advantage, not a universal speedup or RAM reduction.

The INT8-only search found no budget-compliant candidate in 6/6 ARM runs. The search including FP16 storage selected a smaller representation under the same validation budgets. **A manually configured identical storage transform produces the same graph.** Kerneloom automates candidate comparison, policy checks and evidence capture; it does not claim a uniquely faster kernel.

## All six model runs

Data: UCI Daily and Sports Activities, 19 classes, 2,280 test windows from two held-out subjects. Two feature-MLP sizes × three training seeds. The storage and INT8-only protocols share test subjects; this comparison is not an independent external test.

| Model / seed | FP32 bytes | Selected bytes | File reduction | Test accuracy before → after | FP32 p50 ms | Selected p50 ms | Latency change | Independent budget |
|---|---:|---:|---:|---|---:|---:|---:|---|
| 128→64 / 7 | 154,191 | 78,185 | <strong class="result-best">49.29%</strong> | 84.693% → 84.693% | 0.004250 | 0.004208 | -0.99% | Pass |
| 128→64 / 19 | 154,191 | 78,185 | 49.29% | 85.307% → 85.307% | 0.004000 | 0.004208 | 5.20% | FAIL |
| 128→64 / 43 | 154,191 | 78,185 | <strong class="result-best">49.29%</strong> | 86.228% → 86.228% | 0.004042 | 0.004042 | 0.00% | Pass |
| 512→256 / 7 | 1,008,212 | 506,351 | <strong class="result-best">49.78%</strong> | 86.272% → 86.272% | 0.006208 | 0.006291 | 1.34% | Pass |
| 512→256 / 19 | 1,008,212 | 506,351 | <strong class="result-best">49.78%</strong> | 86.228% → 86.228% | 0.006375 | 0.006250 | -1.96% | Pass |
| 512→256 / 43 | 1,008,212 | 506,351 | <strong class="result-best">49.78%</strong> | 84.737% → 84.737% | 0.006667 | 0.006584 | -1.24% | Pass |

Positive latency change means slower; negative means faster. Microsecond differences are noisy. **The 128→64 / seed 19 run failed independent confirmation at 5.2% regression**, despite passing validation. Its threshold was not loosened and the run was not discarded. Size reduction does not imply acceleration. All storage candidates also passed the default validation fidelity limits (relative L2 ≤0.1, cosine ≥0.99); classification results are not being used to disguise failure of those limits.

## Optimization capabilities

1. An optional **FP16 weight-storage candidate**, with explicit Cast back to FP32. The graph remains portable standard ONNX. ORT may fold the constant conversion at load time; compute is not assumed to be FP16.
2. **Deployment budgets**: minimum file reduction and maximum p50 regression alongside a declared quality policy.
3. **Explicit classification gates**: accuracy, macro F1 and per-class recall on validation labels. Default numerical fidelity selection remains available and unchanged.
4. Repeated timing summaries, all candidate decisions, and independent post-selection task/resource confirmation.

The scope is deliberately specific: smaller files that can fit a distribution or storage budget while preserving measured task quality. Peak RAM was roughly unchanged and sometimes higher; we do not advertise memory savings. Startup and energy were not measured.

## Full execution-path comparisons

Every baseline below uses the same reference weights for its model/seed and the same preprocessed inputs. ORT FP32, direct INT8 and direct storage are all retained. Speedup is baseline p50 ÷ row p50; below 1× means slower. The matched direct-storage and Kerneloom artifacts are byte-identical, so their timing differences are measurement noise.

### 128→64 / seed 7

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 84.693% | 0.835103 | 154,191 | 0.004250 | 0.004542 | 1.00× | 159.45 |
| Direct ORT dynamic INT8 | 84.649% | 0.834711 | 41,467 | 0.005166 | 0.005416 | 0.82× | 158.98 |
| Direct ORT static INT8 | 84.781% | 0.835775 | 43,397 | 0.004875 | 0.005250 | 0.87× | 159.56 |
| Direct FP16 storage / FP32 compute | 84.693% | 0.835103 | 78,185 | 0.004042 | 0.004291 | 1.05× | 159.25 |
| Kerneloom selected | 84.693% | 0.835103 | 78,185 | 0.004208 | 0.004500 | 1.01× | 159.59 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

### 128→64 / seed 19

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 85.307% | 0.839035 | 154,191 | 0.004000 | 0.004167 | 1.00× | 159.25 |
| Direct ORT dynamic INT8 | 85.263% | 0.838528 | 41,467 | 0.004959 | 0.005334 | 0.81× | 159.14 |
| Direct ORT static INT8 | 85.307% | 0.839018 | 43,397 | 0.005000 | 0.005292 | 0.80× | 159.44 |
| Direct FP16 storage / FP32 compute | 85.307% | 0.839035 | 78,185 | 0.004125 | 0.004333 | 0.97× | 159.16 |
| Kerneloom selected | 85.307% | 0.839035 | 78,185 | 0.004208 | 0.004458 | 0.95× | 159.47 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

### 128→64 / seed 43

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.228% | 0.849500 | 154,191 | 0.004042 | 0.004211 | 1.00× | 159.05 |
| Direct ORT dynamic INT8 | 86.228% | 0.849632 | 41,467 | 0.004958 | 0.005208 | 0.82× | 159.30 |
| Direct ORT static INT8 | 86.228% | 0.849500 | 43,397 | 0.004833 | 0.005208 | 0.84× | 159.56 |
| Direct FP16 storage / FP32 compute | 86.228% | 0.849500 | 78,185 | 0.004000 | 0.004209 | 1.01× | 159.22 |
| Kerneloom selected | 86.228% | 0.849500 | 78,185 | 0.004042 | 0.004291 | 1.00× | 159.52 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

### 512→256 / seed 7

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.272% | 0.850063 | 1,008,212 | 0.006208 | 0.006458 | 1.00× | 160.16 |
| Direct ORT dynamic INT8 | 86.316% | 0.850556 | 256,711 | 0.007375 | 0.007836 | 0.84× | 159.17 |
| Direct ORT static INT8 | 86.447% | 0.851817 | 261,512 | 0.008917 | 0.009250 | 0.70× | 159.22 |
| Direct FP16 storage / FP32 compute | 86.272% | 0.850063 | 506,351 | 0.006333 | 0.006627 | 0.98× | 160.03 |
| Kerneloom selected | 86.272% | 0.850063 | 506,351 | 0.006291 | 0.006750 | 0.99× | 160.14 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

### 512→256 / seed 19

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.228% | 0.850285 | 1,008,212 | 0.006375 | 0.006750 | 1.00× | 160.22 |
| Direct ORT dynamic INT8 | 86.360% | 0.851577 | 256,711 | 0.007250 | 0.007625 | 0.88× | 159.19 |
| Direct ORT static INT8 | 86.228% | 0.850320 | 261,530 | 0.008917 | 0.009417 | 0.71× | 159.31 |
| Direct FP16 storage / FP32 compute | 86.228% | 0.850285 | 506,351 | 0.007375 | 0.009211 | 0.86× | 160.38 |
| Kerneloom selected | 86.228% | 0.850285 | 506,351 | 0.006250 | 0.006625 | 1.02× | 161.44 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

### 512→256 / seed 43

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 84.737% | 0.834513 | 1,008,212 | 0.006667 | 0.007458 | 1.00× | 161.13 |
| Direct ORT dynamic INT8 | 84.693% | 0.834166 | 256,711 | 0.007417 | 0.007875 | 0.90× | 159.11 |
| Direct ORT static INT8 | 84.781% | 0.835032 | 261,521 | 0.009083 | 0.010085 | 0.73× | 159.53 |
| Direct FP16 storage / FP32 compute | 84.737% | 0.834513 | 506,351 | 0.006480 | 0.007167 | 1.03× | 160.22 |
| Kerneloom selected | 84.737% | 0.834513 | 506,351 | 0.006584 | 0.007417 | 1.01× | 160.19 |

Selection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: 0.000 percentage points. Direct storage matches selected recipe hash: **true**.

## Linux: all execution paths

### Linux 128→64 / seed 7

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 84.605% | 0.833932 | 154,191 | 0.006451 | 0.010023 | 1.00× | 217.56 |
| Direct ORT dynamic INT8 | 84.605% | 0.833962 | 41,467 | 0.008449 | 0.013201 | 0.76× | 217.56 |
| Direct ORT static INT8 | 84.693% | 0.834551 | 43,397 | 0.010911 | 0.015230 | 0.59× | 217.56 |
| Direct FP16 storage / FP32 compute | 84.605% | 0.833932 | 78,185 | 0.006024 | 0.008256 | 1.07× | 217.56 |
| Kerneloom selected | 84.605% | 0.833932 | 78,185 | 0.006042 | 0.006361 | 1.07× | 217.56 |

### Linux 128→64 / seed 19

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 85.307% | 0.839035 | 154,191 | 0.006157 | 0.008446 | 1.00× | 221.52 |
| Direct ORT dynamic INT8 | 85.263% | 0.838528 | 41,467 | 0.008384 | 0.010472 | 0.73× | 221.52 |
| Direct ORT static INT8 | 85.307% | 0.839018 | 43,397 | 0.010400 | 0.010911 | 0.59× | 221.52 |
| Direct FP16 storage / FP32 compute | 85.307% | 0.839035 | 78,185 | 0.006044 | 0.008134 | 1.02× | 221.52 |
| Kerneloom selected | 85.307% | 0.839035 | 78,185 | 0.006255 | 0.008522 | 0.98× | 221.52 |

### Linux 128→64 / seed 43

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.228% | 0.849500 | 154,191 | 0.006290 | 0.008390 | 1.00× | 221.98 |
| Direct ORT dynamic INT8 | 86.228% | 0.849632 | 41,467 | 0.008261 | 0.013026 | 0.76× | 221.98 |
| Direct ORT static INT8 | 86.228% | 0.849500 | 43,397 | 0.010865 | 0.011346 | 0.58× | 221.98 |
| Direct FP16 storage / FP32 compute | 86.228% | 0.849500 | 78,185 | 0.006465 | 0.008690 | 0.97× | 221.98 |

### Linux 512→256 / seed 7

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.447% | 0.851578 | 1,008,212 | 0.013021 | 0.015795 | 1.00× | 225.69 |
| Direct ORT dynamic INT8 | 86.447% | 0.851580 | 256,711 | 0.011470 | 0.015928 | 1.14× | 225.69 |
| Direct ORT static INT8 | 86.535% | 0.852447 | 261,512 | 0.015422 | 0.020385 | 0.84× | 225.69 |
| Direct FP16 storage / FP32 compute | 86.447% | 0.851578 | 506,351 | 0.013332 | 0.015517 | 0.98× | 225.69 |
| Kerneloom selected | 86.447% | 0.851580 | 256,711 | 0.011782 | 0.016007 | 1.11× | 225.69 |

### Linux 512→256 / seed 19

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 86.404% | 0.852011 | 1,008,212 | 0.014633 | 0.021329 | 1.00× | 227.67 |
| Direct ORT dynamic INT8 | 86.535% | 0.853381 | 256,711 | 0.011394 | 0.012188 | 1.28× | 227.67 |
| Direct ORT static INT8 | 86.360% | 0.851541 | 261,530 | 0.015176 | 0.020018 | 0.96× | 227.67 |
| Direct FP16 storage / FP32 compute | 86.404% | 0.852011 | 506,351 | 0.016311 | 0.017030 | 0.90× | 227.67 |
| Kerneloom selected | 86.535% | 0.853381 | 256,711 | 0.011495 | 0.017711 | 1.27× | 227.67 |

### Linux 512→256 / seed 43

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORT FP32 | 84.912% | 0.837149 | 1,008,212 | 0.013335 | 0.015897 | 1.00× | 229.40 |
| Direct ORT dynamic INT8 | 84.868% | 0.836760 | 256,711 | 0.011117 | 0.011643 | 1.20× | 229.40 |
| Direct ORT static INT8 | 85.044% | 0.838212 | 261,512 | 0.014205 | 0.021089 | 0.94× | 229.40 |
| Direct FP16 storage / FP32 compute | 84.912% | 0.837149 | 506,351 | 0.013638 | 0.016340 | 0.98× | 229.40 |
| Kerneloom selected | 84.868% | 0.836760 | 256,711 | 0.011430 | 0.011886 | 1.17× | 229.40 |

## Protocol and reproducibility

Recorded December 3, 2026. Training subjects 1–4 (4,560 windows), calibration subject 5 (1,140), validation subject 6 (1,140), test subjects 7–8 (2,280). Each raw 125×45 window becomes mean/std/min/max/RMS per channel (225 features). Scaling fits training data only; saved scaler parameters are required for deployment. Inference timing excludes feature extraction and scaling.

Two fixed MLP architectures, seeds 7/19/43, 40 epochs, no hyperparameter search. Convergence warnings are retained. The 84.7–86.3% test accuracy range is not SOTA or a foundation-model claim. The INT8-only and storage-inclusive protocols were each committed before their corresponding runs. The storage protocol was defined after observing INT8 validation latency failures. It uses the same trained references, acceptance budgets and already-evaluated test subjects. Independent external validation remains outside this study.

Acceptance: at most 1 percentage point accuracy and macro-F1 loss; 5 percentage points per-class recall loss; at least 10% smaller file; at most 5% p50 regression. All classes must have validation support. Exact discrete output agreement is mandatory. Classification selection explicitly uses a different quality policy from numerical fidelity; both metrics remain reported.

Each inference path has a fresh Python process, one CPU thread, five rounds of 100 warmup and 1,000 measured calls. p50/p95 are medians of the five round summaries. Path order is seeded and shuffled. Peak RSS includes Python, library imports, input arrays, graph loading and inference; it is **not model-only memory**. CPU scheduling is uncontrolled, no confidence interval is claimed, and sub-microsecond differences cannot establish a reliable speed advantage.

Environment: Apple M5 Max, macOS-27.2.1-arm64-arm-64bit, Python 3.12.13, ORT 1.32.0, NumPy 2.5.5, scikit-learn 1.8.0.

~~~sh
uv sync --locked
uv run --with-requirements experiments/dsads/requirements.txt python experiments/dsads/run.py --out artifacts/dsads-v1
uv run --with-requirements experiments/dsads/requirements.txt python experiments/dsads/storage_followup.py --previous artifacts/dsads-v1 --out artifacts/dsads-v2
~~~

[Full source and methodology](https://github.com/lab-ambient/kerneloom/tree/main/experiments/dsads) · [Use deployment policies](cli.md#explicit-deployment-policies) · [UCI HAR results](benchmarks.md)

## Download the evidence

- [results-int8-macos.json](/kerneloom/data/dsads-results-int8-macos.json) — SHA-256: <code>84a09b528aa3cb3aa880b5eee442b51677c200ccb2679ae719110af9990bb797</code>
- [results-storage-macos.json](/kerneloom/data/dsads-results-storage-macos.json) — SHA-256: <code>6c5667cb3cfaef648655a3401ed8636646415d12c788f1b6e40d1d81e19c4c5a</code>
- [results-int8-linux.json](/kerneloom/data/dsads-results-int8-linux.json) — SHA-256: <code>0b8ff93f174b6387b634e033995a233b049ab2dc0689085fa529405e669c9bdb</code>
- [results-storage-linux.json](/kerneloom/data/dsads-results-storage-linux.json) — SHA-256: <code>138d961273c936276251cba243278a97e36c1de99d7d297dab71cb06f826f7da</code>
- [protocol.json](/kerneloom/data/dsads-protocol.json) — SHA-256: <code>46d1d53b687c6a1cd81c5a1349a001223f695277a9a8609425d4b66f57b3ba3f</code>
- [protocol-storage.json](/kerneloom/data/dsads-protocol-storage.json) — SHA-256: <code>d9997d8ef348872e467b4ac34ff1e01978d4be30591a8e2b16affa6a31c7c886</code>

Results include every candidate, validation gates, confusion matrices, test accuracy/F1, five timing rounds, file hashes, and process-memory records. The original failed INT8 search is retained.

Data attribution: Billur Barshan and Kerem Altun (2010), [UCI Daily and Sports Activities, DOI 10.24432/C5C59F](https://doi.org/10.24432/C5C59F), CC BY 4.0. No OpenVINO, TensorRT or ExecuTorch superiority was tested or implied.
