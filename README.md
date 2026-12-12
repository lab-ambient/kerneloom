<a href="https://lab-ambient.github.io/kerneloom/">
  <img src="assets/readme-banner.svg" alt="Kerneloom — measured ONNX optimization. Inspect, compare, validate, deploy." width="100%">
</a>

# Kerneloom

**Compare ONNX optimizations. Keep the evidence.**

[![Checks](https://github.com/lab-ambient/kerneloom/actions/workflows/ci.yml/badge.svg)](https://github.com/lab-ambient/kerneloom/actions/workflows/ci.yml)
[Apache-2.0](LICENSE) · [Experimental alpha](docs/roadmap.md)

Kerneloom helps you **choose an optimization for an existing ONNX sensor model**.
Compare graph rewrites, low-rank compression, quantization and storage options against
explicit quality, size and latency budgets. Keep a report of every candidate, including
failures, and export a selected graph only when it qualifies.

The offline CPU workflow requires no retraining, GPU, account or API key. Its value is
the repeatable comparison and selection process; performance depends on your graph and hardware.

[Explore the website](https://lab-ambient.github.io/kerneloom/) · [Documentation](docs/README.md) ·
[Results](#measured-results) · [Model support](docs/models.md) · [FAQ](docs/faq.md)

## Experimental per-layer allocation

Opt-in per-layer low-rank + INT8 search now measures layer-specific choices under a fixed candidate budget. The exploratory follow-up passed held-out checks on 7/8 models and produced smaller files than tuned ORT in all six jointly passing cases; one random-allocation control was smaller. The original FP32 attempt had no selected adaptive candidate. These are reused benchmarks, not independent confirmation. A prospectively frozen new-dataset MHEALTH run is less favorable: one of four models has a quality-passing size gain (31.26%), two tie direct ORT controls, and one fails in every arm. On the Galaxy S24 family CPU cloud panel, 0/4 met the combined quality, size and latency criteria. The smaller passing CNN was slower in four of five rounds. [All new-data outcomes](experiments/independent-mhealth/).

[Use the feature, inspect the controls and all outcomes](docs/layer-allocation.md).

## Core improvement with real data

New: **reselect saved candidates under changed budgets** without rebuilding. On four trained HAR/DSADS models, all 12 decisions matched a fresh fixed-recipe search. One initial search plus reselects used 24 rather than 72 candidate builds and 2.934 rather than 8.517 seconds in this run. Cached timing is not a new hardware measurement.

[Implementation, fair controls, full results and reproduction](docs/budget-reuse.md).

## Earlier workflow experiment

15/15 decisions matched an independent constraint oracle across five synthetic graph families and three policies. 5 runs selected a graph; 10 returned no feasible candidate. All 5 selected graphs passed held-out fidelity checks, and all 5 attempts to reuse validation data were rejected.

Synthetic engineering cases; no user-adoption or general superiority claim. [Protocol, all outcomes and reproduction](docs/positioning-experiment.md).

## Who this is for

Developers who already have a fixed-shape ONNX sensor model and representative calibration, validation and test data.

Use it when comparing several supported recipes and preserving the selection decision would otherwise require your own experiment harness. Direct ONNX Runtime is a simpler choice when you already know the recipe and have an evaluation workflow.

**Current scope:** Experimental alpha. Compatibility is graph-specific. A smaller or faster candidate is not guaranteed; no qualifying candidate is a valid result. Current optimization selection targets ORT CPU. Separate accelerator confirmation does not establish general GPU or NPU gains.

[Positioning and reusable public copy](docs/positioning.md)

## Run your first experiment

With [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git installed:

```sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked --python 3.12
uv run kerneloom doctor
uv run kerneloom demo --run --out artifacts/first-run
```

Open **`artifacts/first-run/run/report.html`**. The demo creates a seeded synthetic model,
runs real optimization candidates, and independently evaluates the selected graph when one
qualifies. Use a fresh output directory for each run. `uv` can provision Python 3.12.

**Input:** an ONNX graph + representative data splits + budgets.

**Output:** candidate graphs, JSON/HTML evidence, and `selected.onnx` **only when feasible**.

> Experimental alpha. Demo models are untrained fixtures, not pretrained sensor encoders.
> There is no PyPI release yet. [Install with pip from source](docs/getting-started.md#install-with-pip-from-source).

## Why Kerneloom?

- **Make a deployment decision, not just a smaller file.** Compare candidates against optimized FP32 under declared size, latency and quality constraints.
- **Keep failures visible.** Rejected candidates and `no_feasible_candidate` outcomes stay in the report; thresholds are never silently relaxed.
- **Check what matters to your model.** Numerical fidelity by default; optional labeled accuracy, macro F1 and per-class recall gates.
- **Reproduce the decision.** Preserve settings, model hashes, calibration IDs, timing rounds and split-contamination checks.
- **Deploy ordinary ONNX.** Use a compatible ONNX Runtime application, or export a conforming package for [Ambit](https://github.com/lab-ambient/ambit). The optimization toolchain stays offline.

## Read the evidence in context

The studies below test different graphs, hardware and acceptance rules. They show supported mechanisms and scoped outcomes, including failures. They do not establish a general advantage over direct ORT or measured time savings for external users. Start with the quick start to judge whether the workflow fits your model; use the studies to inspect the limits.

## Backend-aware layouts: measured forward speed

An opt-in **`algebraic`** strategy changes tensor layout and fusion boundaries while preserving temporal samples and receptive fields. It emits ordinary ONNX and runs through the same quality/resource gates as the direct ORT controls. No retraining or custom runtime.

**Independent ORT 1.32.0 confirmation, AMD EPYC 9V74:**

| Frozen model | Direct ORT FP32 | Layout + corridor | Full-test accuracy / macro F1 |
| --- | ---: | ---: | --- |
| UCI HAR CNN, seed 19 | 50.015 µs | **40.902 µs · 18.22% lower** | **Unchanged:** 91.8901% / 91.9190% |
| DSADS TCN, seed 7 | 125.769 µs | **110.606 µs · 12.06% lower** | **Unchanged:** 81.6667% / 79.9486% |

**2/6 model/platform panels pass the full zero-observed-quality-loss and separated-timing gate versus FP32 in this version; both are x86.** Neither ARM host platform establishes a full-rule win. Direct static QDQ is faster in the native host panels with lower test quality. Against dynamic INT8, DSADS improves latency by 12.41% and accuracy by 0.2632 percentage points; HAR does not pass zero macro-F1 loss. No general superiority claim.

**Completed Snapdragon CPU follow-up: 80 jobs, 0/2 full-rule corridor wins.** CNN measures 64 versus 52 µs FP32; TCN measures 95 versus 106 µs, but job ranges overlap and its supplementary full-test job is slower (93 versus 89 µs). Both preserve FP32 test accuracy/macro F1. These results do not establish consistent phone acceleration.

The broad screening retains **348 attempts across 12 models**, eight direct recipes, unsupported outcomes and **324 matched runtime configurations**. Independent confirmation covers two ORT versions and three host platforms. Established algebraic identities and channel equalization are not presented as new quantization algorithms. Timing excludes loading/preprocessing and does not establish energy or RAM savings.

[Run algebraic optimization](docs/algebraic-rewrites.md) · [Every result, raw trace and kernel diagnostic](docs/lowlevel-results.md)

## Explicit accelerator confirmation

`kerneloom benchmark-backends` compares a frozen candidate with direct ORT under identical CPU, CUDA, CUDA Graph, TensorRT or QNN configurations. It reuses fixed I/O buffers, verifies actual execution-provider placement, preserves all output tensors and separates transfer-inclusive from bound-forward timing. Unsupported providers and CPU fallback are explicit failures.

**NVIDIA hardware results are not yet validated.** The existing optimizer still selects CPU candidates; accelerator confirmation is a separate stage. [Backend setup and exact boundaries](docs/accelerator-backends.md) · [Matched host/backend evidence](docs/backend-results.md).

The independent named-CPU repeat measures **17.67% lower host latency** for DSADS TCN on **Intel Xeon 8573C**, with unchanged observed FP32 accuracy/macro F1; HAR on AMD EPYC 7763 improves only 3.76% and misses the timing gate. Direct static QDQ remains faster in both cases. The initial run and every failed control are retained.

The completed **96-job Snapdragon NPU study and boundary ablation** retain all full-split outputs and five profiles per configuration. No rewrite/control pair establishes a stable NPU-only speedup under the original-quality rule. Moving QDQ I/O to NPU removes CPU boundaries but does not establish a stable same-graph quality-preserving speedup. These are target-dependent observations, not universal ORT superiority. [Complete comparisons and reproducible raw evidence](docs/backend-results.md).

## Beyond a direct ORT recipe

Kerneloom now **rewrites supported Conv1D / MatMul / Gemm operators into smaller low-rank factors**
using calibration activations, then measures FP32 and INT8 versions. This changes the graph's
work; execution still uses ORT. The weighted-SVD mathematics is established prior art.

**12 trained sequence models × 2 platforms × 3 comparison arms.** CNNs, residual TCNs and
compact attention models on UCI HAR and DSADS; frozen checkpoints included, no retraining
needed. Compare with a **12-candidate tuned direct-ORT grid** and ordinary SVD under the same
attempt cap. All outcomes are retained.

| Scoped positive case: HAR CNN, seed 19, macOS ARM | Tuned direct ORT | Weighted structural + INT8 |
|---|---:|---:|
| ONNX file bytes | 67,134 | **40,367 · 39.87% smaller** |
| Independent p50 | 0.016333 ms | **0.015125 ms · 7.40% lower** |
| Clean test accuracy | 91.79% | 91.65% |
| Clean + all three stress quality gates | PASS | PASS |

**1 of 24 model/platform cases meets the strict win criterion. Linux: 0 of 12.** Ordinary SVD
did not improve this positive case. A separate-process timing confirmation retained >1.05×
speedup in all five paired rounds. Other cases include no benefit, slower candidates and test
quality failures. These are small experimental classifiers, not certified foundation encoders;
this is a narrow measured advantage, not general superiority or a new quantization algorithm.

[Run structural compression](docs/structural-compression.md) · [All 24 outcomes and costs](docs/sequence-results.md) ·
[Frozen models, protocol and raw evidence](experiments/sequence-models/README.md)

## Android and Qualcomm experiments

Build a standalone **Android CPU benchmark APK in GitHub Actions**, with frozen models,
subject-disjoint data and seven matched recipe arms. Run full labeled evaluation, repeated
latency measurements and sustained replay, then export raw results. The Qualcomm SDK adapter
adds bounded, resumable compile/profile/inference jobs with complete failure records.

**Hardware evidence is separate from implementation:** Linux reference runs and Android
emulator checks do not establish phone/NPU performance. A physical phone run or authenticated
Qualcomm job is required. No measured energy or battery-life claim is made.

**Prior low-rank/temporal study—four complete Snapdragon CPU panels:** 144 cloud jobs, 18 executed graphs and 67,920 labeled input evaluations. Weighted low-rank FP32 and direct dynamic INT8 both reached 91.585% test accuracy; raw trace median latency was 40 versus 54 µs. Direct static QDQ was faster at 33 µs with 91.415% accuracy. Job ranges overlap; this is a measured trade-off, not general or statistically established superiority. [All results and raw records](docs/qualcomm-results.md).

**New compute-reduction experiment:** temporal-tail thinning reduced convolution work without reducing parameter count. All three validation-selected candidates completed device testing; **0/3 met the combined zero-observed-quality-loss and separated-timing gate**. UCI HAR seed 19 was faster but lost test accuracy; DSADS seed 7 preserved accuracy but slightly reduced macro F1; DSADS seed 19 lost quality and did not improve the primary timing aggregate. Direct static QDQ remained fastest in every panel. [Method, complete controls and limitations](docs/temporal-tail.md).

[Device experiment guide](experiments/mobile/README.md) ·
[Build APKs](https://github.com/lab-ambient/kerneloom/actions/workflows/mobile.yml) ·
[Qualcomm cloud workflow](https://github.com/lab-ambient/kerneloom/actions/workflows/qualcomm.yml)

## Budgeted mixed precision

Keep sensitive nodes in FP32, quantize other eligible nodes with INT8, and compare joint
assignments with greedy, beam or seeded random search. Every sensitivity probe and failed
candidate counts toward the budget. Optional noise, offset, gain and explicit input-loss
scenarios must each pass the declared quality policy.

```sh
uv run kerneloom demo --run --architecture tcn --mixed-precision \
  --out artifacts/mixed-demo
```

This is an untrained synthetic demonstration. On your own model, pass a settings file with
`search_strategy: "beam"` and an explicit `--stress-suite`. Independent evaluation automatically
reuses the saved suite and selection policy. No retraining is required.

**Evidence boundary:** the six-model DSADS comparison found no joint-search advantage over
matched direct dynamic INT8. The new mechanism is implemented and tested; research superiority
is not established. All search arms, costs, failures and raw records are public.

[Algorithm and quickstart](docs/mixed-precision.md) · [Stress schema](docs/stress-testing.md) ·
[All comparison results](docs/mixed-precision-results.md) · [Reproduce](experiments/mixed-precision/README.md)

## Measured results

[![DSADS deployment study: Linux larger MLPs have 74.5% smaller files and 9.5–21.4% lower p50 versus optimized ORT FP32. ARM storage files are 49.3–49.8% smaller; 5 of 6 pass latency budgets.](assets/deployment-evidence.svg)](https://lab-ambient.github.io/kerneloom/docs/deployment-results/)

**Six trained MLPs, two CPU platforms, all outcomes published.** UCI Daily and Sports Activities:
19 classes; two model sizes × three seeds; 2,280 test windows from two held-out subjects.

| Tested setting                                   | File reduction | Independent evaluation vs optimized ORT FP32                     |
| :----------------------------------------------- | -------------: | :--------------------------------------------------------------- |
| Linux x86_64 · 3 larger MLPs · dynamic INT8      |      **74.5%** | **9.5–21.4% lower p50**; declared task and resource budgets pass |
| macOS ARM · 6 MLPs · FP16 storage / FP32 compute | **49.3–49.8%** | Test accuracy unchanged in 6/6; latency budget passes in **5/6** |

One ARM run exceeded the ≤5% latency-regression budget at 5.2%; one smaller Linux model
found no feasible candidate. Direct ORT INT8 or the identical manual storage transform can
produce the same graphs. **These are gains over FP32, not over equivalent direct recipes.**
No consistent RAM benefit was established. The INT8-only and storage-inclusive protocols
reuse test subjects; this is not a fresh external test.

[Explore all results](https://lab-ambient.github.io/kerneloom/docs/deployment-results/) ·
[Reproduce the study and inspect raw JSON](experiments/dsads/README.md) ·
[UCI HAR results, including negative outcomes](experiments/uci-har/README.md)

## Where it fits

```text
Your trained ONNX model + representative windows + budgets
                             │
                     Kerneloom experiments
                inspect → compare → select → evaluate
                             │
                   Standard ONNX + evidence
                             │
             Your ONNX Runtime app · Optional Ambit package
```

Kerneloom uses [ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
for quantization and execution. It adds **calibration-aware structural rewrites, bounded search, quality gates and
traceable selection**. It is not a new inference engine, quantization algorithm or model trainer.
See [Kerneloom vs ONNX Runtime vs Ambit](docs/comparison.md).

<details>
<summary><strong>Bring your own encoder — commands and data requirements</strong></summary>

Prepare a self-contained ONNX graph and separate calibration, validation and test manifests.
The [dataset contract](docs/data-contract.md) defines exact tensor shapes, dtypes and group IDs.
Preprocessing must already match your model: Kerneloom does not infer physical units,
resample streams or align clocks.

```sh
uv run kerneloom inspect encoder.onnx
uv run kerneloom optimize \
  --model encoder.onnx \
  --calibration data/calibration.json \
  --validation data/validation.json \
  --out artifacts/encoder-run
```

The input graph stays unchanged. On a successful selection, evaluate independently:

```sh
uv run kerneloom evaluate \
  --reference encoder.onnx \
  --model artifacts/encoder-run/selected.onnx \
  --data data/test.json --run artifacts/encoder-run
```

Use `--run` to check model identity and detect reused development groups, sample IDs and
identical input records. The [CLI reference](docs/cli.md) covers settings and exit behavior.

</details>

## Supported today

| Area       | Scope                                                                                                 |
| :--------- | :---------------------------------------------------------------------------------------------------- |
| Graphs     | Fixed-shape, self-contained ONNX; stock operators; float32, bool and int64 bindings                   |
| Recipes    | Dynamic INT8 MatMul/Gemm; static QDQ MatMul/Gemm/Conv; optional FP16 weight storage with FP32 compute |
| Structure  | Calibration-weighted low-rank constant-weight MatMul/Gemm and ungrouped Conv1D; FP32/INT8 factors |
| Search     | Coverage-stratified calibration; budgeted random/greedy/beam INT8/FP32 joint search                 |
| Evaluation | Clean + explicit stress scenarios; fidelity/task gates; bytes and warmed CPU p50/p95       |
| Runtime    | ONNX Runtime CPUExecutionProvider; optional gated Ambit export                                        |

[Model coverage](docs/models.md) · [Dataset contract](docs/data-contract.md) · [CLI reference](docs/cli.md)

Support is graph-specific. The five architecture fixtures are not certified pretrained
checkpoints. Fidelity is not task accuracy; file size is not peak RAM; timings exclude
preprocessing and loading. Test the exported graph on your deployment hardware.

## Build with us

Try your own model, [report a reproducible result](https://github.com/lab-ambient/kerneloom/issues/new/choose),
or help with [a first contribution](https://github.com/lab-ambient/kerneloom/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22).
If this workflow is useful to you, **star the repository** to keep it close.

[Contributing](CONTRIBUTING.md) · [Roadmap](docs/roadmap.md) · [Support](SUPPORT.md) · [Security](SECURITY.md)

Built by **[Lab Ambient](https://github.com/lab-ambient)**. Code is [Apache-2.0](LICENSE).
Third-party models and datasets retain their own licenses.

## Integration improvements

[One configuration with split preflight, selection and independent testing](docs/workflow.md). Includes reproducible checks, current limitations and an external comparison protocol that has not yet been run.
