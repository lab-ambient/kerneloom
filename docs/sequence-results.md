# Trained sequence models: structural compression vs tuned ORT

**This comparison changes the graph, not only the dtype.** Calibration-weighted low-rank
factors are compared with a 12-candidate direct-ORT grid and ordinary weight-only SVD.
The networks use sensor windows rather than engineered feature vectors. These are small
experimental CNN/TCN/attention models, not foundation encoders or SOTA reproductions.

Every architecture and seed is included. Test quality covers clean inputs and three stress
scenarios; a strict win needs ≥10% smaller files and >1.05× speedup in every paired round
against the direct-ORT deployment. A faster graph that fails quality is **not a win**.

## linux-dsads

Weighted structural method: **0/6 strict wins**. Runtime: x86_64, ORT 1.32.0.

| Model | Tuned ORT deployment | Weighted deployment | Weighted test quality | Smaller vs ORT | Speedup vs ORT | Every-round speedup range |
|---|---|---|---|---:|---:|---:|
| cnn-seed-7 | ort_s8_reduced | ort_u8_minmax | PASS | 0.05% | 0.998× | 0.980–1.015× |
| cnn-seed-19 | fp32_fallback | fp32_fallback | PASS | 0.00% | 1.004× | 0.998–1.019× |
| tcn-seed-7 | ort_u8_minmax | ort_u8_minmax | FAIL | 0.00% | 0.990× | 0.984–1.024× |
| tcn-seed-19 | ort_u8_percentile | ort_s8_percentile | FAIL | -0.15% | 0.565× | 0.559–0.575× |
| attention-seed-7 | dynamic_int8 | dynamic_int8 | FAIL | 0.00% | 1.000× | 0.986–1.012× |
| attention-seed-19 | dynamic_int8 | fp32_fallback | PASS | -87.14% | 0.956× | 0.946–0.969× |

Speedup is ORT p50 / candidate p50; below 1 means slower. Negative file reduction means larger.
`fp32_fallback` means the validation search selected nothing; its reported quality may itself fail
the absolute 75% floor. Noise between measurements of identical graphs is not an algorithm benefit.

### All three arms, costs and independent quality

| Model | Arm | Attempts | Search seconds | Bytes | Test p50 ms | Clean accuracy | Worst stress accuracy | Test quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cnn-seed-7 | ort_tuned | 12 | 7.040 | 80,707 | 0.022867 | 81.05% | 80.79% | PASS |
| cnn-seed-7 | svd | 12 | 4.444 | 80,707 | 0.023091 | 81.01% | 80.96% | PASS |
| cnn-seed-7 | weighted | 12 | 7.645 | 80,665 | 0.022923 | 81.01% | 80.96% | PASS |
| cnn-seed-19 | ort_tuned | 12 | 7.068 | 273,133 | 0.051036 | 78.07% | 78.03% | PASS |
| cnn-seed-19 | svd | 12 | 4.449 | 273,133 | 0.051890 | 78.07% | 78.03% | PASS |
| cnn-seed-19 | weighted | 12 | 7.638 | 273,133 | 0.050828 | 78.07% | 78.03% | PASS |
| tcn-seed-7 | ort_tuned | 12 | 10.969 | 57,812 | 0.040754 | 82.15% | 81.58% | FAIL |
| tcn-seed-7 | svd | 12 | 6.625 | 57,812 | 0.041948 | 82.15% | 81.58% | FAIL |
| tcn-seed-7 | weighted | 12 | 11.645 | 57,812 | 0.041173 | 82.15% | 81.58% | FAIL |
| tcn-seed-19 | ort_tuned | 12 | 11.903 | 57,812 | 0.041606 | 76.01% | 74.17% | FAIL |
| tcn-seed-19 | svd | 12 | 7.394 | 57,900 | 0.073414 | 76.01% | 74.17% | FAIL |
| tcn-seed-19 | weighted | 12 | 11.952 | 57,900 | 0.073645 | 76.01% | 74.17% | FAIL |
| attention-seed-7 | ort_tuned | 12 | 13.794 | 114,743 | 0.067213 | 77.68% | 76.80% | FAIL |
| attention-seed-7 | svd | 12 | 7.540 | 114,743 | 0.067380 | 77.68% | 76.80% | FAIL |
| attention-seed-7 | weighted | 12 | 13.480 | 114,743 | 0.067227 | 77.68% | 76.80% | FAIL |
| attention-seed-19 | ort_tuned | 12 | 13.762 | 114,743 | 0.068437 | 80.35% | 79.91% | PASS |
| attention-seed-19 | svd | 12 | 7.509 | 214,728 | 0.071386 | 80.31% | 79.91% | PASS |
| attention-seed-19 | weighted | 12 | 13.399 | 214,728 | 0.071606 | 80.31% | 79.91% | PASS |

[Every candidate](../experiments/sequence-models/results-linux-dsads.json) · [Lossless raw evidence](../experiments/sequence-models/raw-linux-dsads.json.gz)

## linux-har

Weighted structural method: **0/6 strict wins**. Runtime: x86_64, ORT 1.32.0.

| Model | Tuned ORT deployment | Weighted deployment | Weighted test quality | Smaller vs ORT | Speedup vs ORT | Every-round speedup range |
|---|---|---|---|---:|---:|---:|
| cnn-seed-7 | fp32_fallback | fp32_fallback | FAIL | 0.00% | 1.001× | 0.999–1.003× |
| cnn-seed-19 | ort_u8_percentile_999 | ort_s8_entropy | PASS | -0.05% | 1.003× | 0.997–1.007× |
| tcn-seed-7 | fp32_fallback | fp32_fallback | FAIL | 0.00% | 0.999× | 0.995–1.001× |
| tcn-seed-19 | fp32_fallback | factor_1_fp32 | FAIL | 38.77% | 1.172× | 1.169–1.176× |
| attention-seed-7 | dynamic_int8 | dynamic_int8 | PASS | 0.00% | 0.999× | 0.995–1.014× |
| attention-seed-19 | dynamic_int8 | dynamic_int8 | PASS | 0.00% | 1.002× | 0.997–1.005× |

Speedup is ORT p50 / candidate p50; below 1 means slower. Negative file reduction means larger.
`fp32_fallback` means the validation search selected nothing; its reported quality may itself fail
the absolute 75% floor. Noise between measurements of identical graphs is not an algorithm benefit.

### All three arms, costs and independent quality

| Model | Arm | Attempts | Search seconds | Bytes | Test p50 ms | Clean accuracy | Worst stress accuracy | Test quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cnn-seed-7 | ort_tuned | 12 | 4.797 | 219,704 | 0.033800 | 91.72% | 73.19% | FAIL |
| cnn-seed-7 | svd | 12 | 2.867 | 219,704 | 0.033791 | 91.72% | 73.19% | FAIL |
| cnn-seed-7 | weighted | 12 | 5.058 | 219,704 | 0.033783 | 91.72% | 73.19% | FAIL |
| cnn-seed-19 | ort_tuned | 12 | 4.744 | 67,102 | 0.021435 | 91.72% | 77.54% | PASS |
| cnn-seed-19 | svd | 12 | 2.861 | 67,134 | 0.021535 | 91.79% | 77.47% | PASS |
| cnn-seed-19 | weighted | 12 | 5.046 | 67,134 | 0.021373 | 91.79% | 77.47% | PASS |
| tcn-seed-7 | ort_tuned | 12 | 8.583 | 124,032 | 0.064572 | 88.67% | 62.44% | FAIL |
| tcn-seed-7 | svd | 12 | 4.995 | 124,032 | 0.064588 | 88.67% | 62.44% | FAIL |
| tcn-seed-7 | weighted | 12 | 8.976 | 124,032 | 0.064609 | 88.67% | 62.44% | FAIL |
| tcn-seed-19 | ort_tuned | 12 | 8.632 | 124,032 | 0.064759 | 91.35% | 76.65% | PASS |
| tcn-seed-19 | svd | 12 | 5.025 | 124,032 | 0.064855 | 91.35% | 76.65% | PASS |
| tcn-seed-19 | weighted | 12 | 9.000 | 75,945 | 0.055272 | 90.13% | 76.21% | FAIL |
| attention-seed-7 | ort_tuned | 12 | 11.147 | 79,506 | 0.059415 | 91.82% | 79.13% | PASS |
| attention-seed-7 | svd | 12 | 5.849 | 79,506 | 0.059925 | 91.82% | 79.13% | PASS |
| attention-seed-7 | weighted | 12 | 9.158 | 79,506 | 0.059476 | 91.82% | 79.13% | PASS |
| attention-seed-19 | ort_tuned | 12 | 11.176 | 79,506 | 0.059497 | 92.67% | 76.82% | PASS |
| attention-seed-19 | svd | 12 | 5.868 | 79,506 | 0.059479 | 92.67% | 76.82% | PASS |
| attention-seed-19 | weighted | 12 | 10.667 | 79,506 | 0.059382 | 92.67% | 76.82% | PASS |

[Every candidate](../experiments/sequence-models/results-linux-har.json) · [Lossless raw evidence](../experiments/sequence-models/raw-linux-har.json.gz)

## macos-dsads

Weighted structural method: **0/6 strict wins**. Runtime: arm64, ORT 1.32.0.

| Model | Tuned ORT deployment | Weighted deployment | Weighted test quality | Smaller vs ORT | Speedup vs ORT | Every-round speedup range |
|---|---|---|---|---:|---:|---:|
| cnn-seed-7 | ort_s8_entropy | ort_s8_entropy | PASS | 0.00% | 1.012× | 0.996–1.020× |
| cnn-seed-19 | fp32_fallback | fp32_fallback | PASS | 0.00% | 1.012× | 0.992–1.012× |
| tcn-seed-7 | ort_s8_minmax | ort_s8_percentile | PASS | 0.00% | 1.002× | 0.999–1.004× |
| tcn-seed-19 | ort_s8_percentile_999 | ort_s8_percentile | FAIL | -0.03% | 1.001× | 0.999–1.001× |
| attention-seed-7 | fp32_fallback | fp32_fallback | PASS | 0.00% | 1.001× | 1.000–1.003× |
| attention-seed-19 | fp32_fallback | fp32_fallback | PASS | 0.00% | 1.000× | 1.000–1.002× |

Speedup is ORT p50 / candidate p50; below 1 means slower. Negative file reduction means larger.
`fp32_fallback` means the validation search selected nothing; its reported quality may itself fail
the absolute 75% floor. Noise between measurements of identical graphs is not an algorithm benefit.

### All three arms, costs and independent quality

| Model | Arm | Attempts | Search seconds | Bytes | Test p50 ms | Clean accuracy | Worst stress accuracy | Test quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cnn-seed-7 | ort_tuned | 12 | 4.387 | 80,707 | 0.020917 | 81.01% | 80.96% | PASS |
| cnn-seed-7 | svd | 12 | 2.762 | 80,707 | 0.020667 | 81.01% | 80.96% | PASS |
| cnn-seed-7 | weighted | 12 | 4.770 | 80,707 | 0.020667 | 81.01% | 80.96% | PASS |
| cnn-seed-19 | ort_tuned | 12 | 4.407 | 273,133 | 0.041792 | 78.07% | 78.03% | PASS |
| cnn-seed-19 | svd | 12 | 2.757 | 273,133 | 0.042355 | 78.07% | 78.03% | PASS |
| cnn-seed-19 | weighted | 12 | 4.788 | 273,133 | 0.041292 | 78.07% | 78.03% | PASS |
| tcn-seed-7 | ort_tuned | 12 | 8.317 | 57,900 | 0.044125 | 82.15% | 81.58% | FAIL |
| tcn-seed-7 | svd | 12 | 5.316 | 57,900 | 0.044166 | 82.15% | 81.58% | FAIL |
| tcn-seed-7 | weighted | 12 | 8.959 | 57,900 | 0.044042 | 81.54% | 81.71% | PASS |
| tcn-seed-19 | ort_tuned | 12 | 8.211 | 57,882 | 0.044167 | 76.97% | 74.17% | FAIL |
| tcn-seed-19 | svd | 12 | 5.338 | 57,900 | 0.044083 | 76.01% | 74.17% | FAIL |
| tcn-seed-19 | weighted | 12 | 9.013 | 57,900 | 0.044125 | 76.01% | 74.17% | FAIL |
| attention-seed-7 | ort_tuned | 12 | 8.394 | 214,728 | 0.061208 | 78.03% | 76.89% | PASS |
| attention-seed-7 | svd | 12 | 4.725 | 214,728 | 0.061083 | 78.03% | 76.89% | PASS |
| attention-seed-7 | weighted | 12 | 8.456 | 214,728 | 0.061167 | 78.03% | 76.89% | PASS |
| attention-seed-19 | ort_tuned | 12 | 8.401 | 214,728 | 0.061834 | 80.31% | 79.91% | PASS |
| attention-seed-19 | svd | 12 | 4.710 | 214,728 | 0.061916 | 80.31% | 79.91% | PASS |
| attention-seed-19 | weighted | 12 | 8.470 | 214,728 | 0.061833 | 80.31% | 79.91% | PASS |

[Every candidate](../experiments/sequence-models/results-macos-dsads.json) · [Lossless raw evidence](../experiments/sequence-models/raw-macos-dsads.json.gz)

## macos-har

Weighted structural method: **1/6 strict wins**. Runtime: arm64, ORT 1.32.0.

| Model | Tuned ORT deployment | Weighted deployment | Weighted test quality | Smaller vs ORT | Speedup vs ORT | Every-round speedup range |
|---|---|---|---|---:|---:|---:|
| cnn-seed-7 | fp32_fallback | fp32_fallback | FAIL | 0.00% | 0.996× | 0.949–1.002× |
| cnn-seed-19 **WIN** | ort_s8_entropy | factor_1_int8 | PASS | 39.87% | 1.080× | 1.074–1.086× |
| tcn-seed-7 | fp32_fallback | fp32_fallback | FAIL | 0.00% | 1.000× | 0.999–1.000× |
| tcn-seed-19 | fp32_fallback | factor_1_fp32 | FAIL | 38.77% | 1.316× | 1.315–1.359× |
| attention-seed-7 | fp32_fallback | fp32_fallback | PASS | 0.00% | 1.000× | 0.991–1.002× |
| attention-seed-19 | fp32_fallback | fp32_fallback | PASS | 0.00% | 0.996× | 0.992–0.996× |

Speedup is ORT p50 / candidate p50; below 1 means slower. Negative file reduction means larger.
`fp32_fallback` means the validation search selected nothing; its reported quality may itself fail
the absolute 75% floor. Noise between measurements of identical graphs is not an algorithm benefit.

### All three arms, costs and independent quality

| Model | Arm | Attempts | Search seconds | Bytes | Test p50 ms | Clean accuracy | Worst stress accuracy | Test quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cnn-seed-7 | ort_tuned | 12 | 2.880 | 219,704 | 0.021292 | 91.72% | 73.19% | FAIL |
| cnn-seed-7 | svd | 12 | 1.666 | 219,704 | 0.021417 | 91.72% | 73.19% | FAIL |
| cnn-seed-7 | weighted | 12 | 2.956 | 219,704 | 0.021375 | 91.72% | 73.19% | FAIL |
| cnn-seed-19 | ort_tuned | 12 | 2.919 | 67,134 | 0.016333 | 91.79% | 77.47% | PASS |
| cnn-seed-19 | svd | 12 | 1.671 | 67,134 | 0.016375 | 91.79% | 77.47% | PASS |
| cnn-seed-19 | weighted | 12 | 2.964 | 40,367 | 0.015125 | 91.65% | 77.64% | PASS |
| tcn-seed-7 | ort_tuned | 12 | 6.473 | 124,032 | 0.087500 | 88.67% | 62.44% | FAIL |
| tcn-seed-7 | svd | 12 | 4.104 | 124,032 | 0.087500 | 88.67% | 62.44% | FAIL |
| tcn-seed-7 | weighted | 12 | 6.878 | 124,032 | 0.087541 | 88.67% | 62.44% | FAIL |
| tcn-seed-19 | ort_tuned | 12 | 6.494 | 124,032 | 0.087459 | 91.35% | 76.65% | PASS |
| tcn-seed-19 | svd | 12 | 4.099 | 124,032 | 0.086875 | 91.35% | 76.65% | PASS |
| tcn-seed-19 | weighted | 12 | 6.901 | 75,945 | 0.066459 | 90.13% | 76.21% | FAIL |
| attention-seed-7 | ort_tuned | 12 | 7.642 | 177,619 | 0.057541 | 91.92% | 79.23% | PASS |
| attention-seed-7 | svd | 12 | 4.260 | 177,619 | 0.057542 | 91.92% | 79.23% | PASS |
| attention-seed-7 | weighted | 12 | 6.448 | 177,619 | 0.057541 | 91.92% | 79.23% | PASS |
| attention-seed-19 | ort_tuned | 12 | 7.554 | 177,619 | 0.057500 | 92.70% | 76.93% | PASS |
| attention-seed-19 | svd | 12 | 4.151 | 177,619 | 0.057833 | 92.70% | 76.93% | PASS |
| attention-seed-19 | weighted | 12 | 7.628 | 177,619 | 0.057708 | 92.70% | 76.93% | PASS |

**Separate-process confirmation, cnn-seed-19:** paired speedups 1.058–1.082×; median 1.061×. The model, thresholds and selection were unchanged. This is a repeat on the same host, not new task data.

[Every candidate](../experiments/sequence-models/results-macos-har.json) · [Lossless raw evidence](../experiments/sequence-models/raw-macos-har.json.gz)

## What the negative cases tell us

For HAR CNN seed 19 on Linux, the same energy-0.999 factor/INT8 candidate is 40,367 bytes
and passes validation quality, but its validation p50 is 0.024787 ms. The weighted arm chooses
a faster direct recipe. Compression alone does not establish a latency win; operator dispatch,
QDQ and backend implementation are possible contributors, not profiled causal conclusions.

HAR TCN seed 19 selects a smaller/faster factor graph on both hosts but loses too much test
quality. Several other models fail the absolute stress floor even in FP32. This motivates
validation-driven layer/rank allocation and stronger base models, not relaxing thresholds on test.
The attention cases do not demonstrate structural gains. Established pretrained encoders and
embedding/retrieval tasks still need independent evidence; these small classifiers do not cover them.

## How strong is this evidence?

The study demonstrates a concrete structural-optimization capability and a narrow measured benefit
where one is marked WIN. It does **not** establish a general advantage, original SVD mathematics,
universal robustness, or comprehensive model coverage. Failures and fallbacks are not removed.

The 12 models cover two datasets, three architectures and two seeds. All use the same frozen binaries
and exact input fingerprints across platform reproductions. HAR has 2,947 test windows; DSADS has
2,280. Per-channel normalization fits training data only. These public test subjects were used in
earlier feature-model studies, so this is not a new external cohort. Architectures and training
epochs were fixed; no test-driven reselection is performed. The pre-protocol pilot is disclosed.

Clean and every stress scenario must have ≥75% accuracy, ≤1 percentage point accuracy/macro-F1
loss versus FP32 and ≤5 points per-class recall loss. Labels are assumed invariant under standardized
noise, gain and channel imputation. FP32 can itself fail this requirement. Stress scenarios are not
a physical failure simulator or evidence of health/clinical validity.

All arms share six direct candidates and the same 12-attempt cap. The direct arm spends six more
on ORT calibration/dtype/range choices; structural arms spend six on energy/rank representations.
Profiling/SVD cost is included in wall time. Quantization, storage and execution use the same ORT
backend. The new work is the calibration-aware graph rewrite and its measured selection, not a faster kernel.

Five timing rounds are interleaved and shuffled, one ORT thread, 100 warmups and 1,000 invocations
per path per round. This excludes loading, preprocessing, model training and startup. CPU frequency
is uncontrolled; the per-round criterion is not a statistical confidence interval or device guarantee.

[Reproduce from frozen checkpoints](../experiments/sequence-models/README.md) · [Algorithm and supported operators](structural-compression.md). Remaining work includes established
pretrained sensor encoders, new external cohorts, retrieval/embedding tasks, mobile targets, memory/energy
measurements and architecture-aware rank allocation. This framework remains experimental.
