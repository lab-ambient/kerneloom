# Android and Qualcomm device comparisons

Build the APK and complete comparison bundles **in GitHub Actions**. No Android Studio,
Python on the phone, retraining, or local model preparation is required for that path.
Actual Android hardware results still require a phone run; actual Qualcomm results require
an AI Hub account/API token. Emulator checks and Linux timings are explicitly separate.

[Published Linux reference results](../../docs/mobile-host-results-v2.md) include all cases and raw records; physical-device evidence is tracked separately.

## What is compared

Two datasets × six frozen models × seven arms = **84 planned model/recipe cases**:
CNN, residual TCN and compact attention, seeds 7 and 19, on UCI HAR and DSADS.
The [frozen protocol](protocol.json) includes FP32, direct dynamic INT8, direct static QDQ,
ordinary SVD FP32, calibration-weighted FP32, weighted dynamic INT8 and weighted static QDQ.
**Protocol v2** uses the same `reduce_range=True` configuration for direct and weighted
quantized arms: signed weights occupy a 7-bit range in INT8 storage. This mitigates
U8S8 saturation on non-VNNI x86 kernels; it is not a novel quantizer or packed INT7.
[ORT documents the limitation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection).
The original protocol-v1 host records remain published separately. Subsequent v1
Android CI checks exposed weighted-QDQ output discrepancies, so a passing v1 smoke
run alone must not be treated as general cross-platform conformance. V2 retains
the original numerical tolerances and expands emulator checks to all six models
on both datasets. CPU identity and ISA flags are recorded when available.

The retained energy is fixed at 0.999; this is not a target-device search or a repetition
of the earlier 12-candidate tuned-ORT study. Unsupported or unhelpful transforms remain
failed rows. The SVD arm is an ablation, not part of the Kerneloom selection pool.

Candidates use only 64 calibration windows. Every available validation/test window is
included in a full bundle. Existing subject-disjoint splits, training normalization,
checkpoint hashes and attribution come from the [sequence study](../sequence-models/README.md).
These public subjects have been used in previous experiments; this is not a new independent
cohort. Models are small experimental classifiers, not pretrained foundation encoders.

Selection uses validation quality and timing only. The fastest feasible direct recipe is
compared with the fastest feasible direct-or-weighted recipe. Both must meet the fixed
held-out quality policy for a positive claim; a failed test does not trigger reselection.
All arms, confusion matrices, per-class recall, file sizes, build costs and failures are
retained. This initial study is clean-input classification, not the existing stress-suite
study, live sensor acquisition, or an adaptive event-detection experiment.

[Full Qualcomm CPU results](../../docs/qualcomm-results.md) publish the complete original
48-job panel, full labeled quality, all five profiles per executable arm, raw tensors and
recomputable records. The [initial pilot](../../docs/qualcomm-pilot.md) remains historical evidence.
The separate [temporal-tail study](../../docs/temporal-tail.md) uses frozen validation-selected
compute-reduction candidates and a stricter zero-observed accuracy/macro-F1 loss gate.

## Algebraic layout follow-up

The [layout/runtime study](../../docs/lowlevel-results.md) retains 348 screening attempts, 324 matched configurations, two ORT versions on three host platforms, and 80 completed Qualcomm jobs. Scoped x86 gains persist with ORT 1.32.0; neither phone panel establishes a consistent full-rule advantage. [Frozen five-arm Android packages](https://github.com/lab-ambient/kerneloom/actions/runs/47448453728) pass all ten emulator smoke executions; physical HONOR testing remains separate.

## Verification record

[Build/run evidence and APK SHA-256](validation.json) records the successful cloud builds,
Android API 35 x86_64 instrumentation check, and credentials-free Qualcomm plan workflow.
The instrumentation test executes every successfully generated graph in an eight-window
smoke bundle for each dataset and checks validation/test outputs against host expectations;
ineligible candidates stay failed build rows.
FP32 candidates must pass numerical parity. Quantized candidates exceeding the unchanged
1e-3 absolute/relative tolerance are explicitly marked `incompatible`, retain predictions
and error measurements, and are excluded from timing and deployment selection. CI verifies
this rejection behavior; a green functional job does **not** mean all quantized recipes
conformed. The exported instrumentation JSON lists every accepted/rejected candidate.
Across v2 cloud workers, the rejected count varied from one to fourteen. The latest
run rejected weighted-static branches and weighted-attention dynamic branches. Reduced
range did not establish portability, and the exact kernel-level cause remains unproven;
these branches are not certified portable. Direct ORT controls passed this smoke check. It does not certify every architecture/device combination. No physical Android or
Qualcomm-hosted inference result is claimed until the corresponding job has actually run.

The latest recorded v2 emulator run contains **58 numerically conforming candidates**,
14 incompatible candidate(s) excluded from deployment selection, and 12 retained
ordinary-SVD build failures. Each executable candidate used only the first eight
validation and test windows: this is not full-split accuracy validation or physical
hardware performance evidence. Exact native manifests, raw JSON and hashes are retained
in the verification record above.

## 1. Cloud build: get an APK and experiment data

Open [mobile-benchmarks](https://github.com/lab-ambient/kerneloom/actions/workflows/mobile.yml)
and run the workflow, or use the most recent successful run. It:

1. Downloads/checks the public archives and reconstructs the exact frozen data and models.
2. Generates all 42 cases per dataset, keeping graph-generation and execution failures.
3. Runs complete Linux CPU quality/timing controls, clearly labeled `host_cpu`.
4. Builds an APK per dataset containing the normalized data, model graphs and expected outputs.
5. Runs a separate small Android emulator installation/native-inference check.

Artifacts `mobile-uci-har` and `mobile-dsads` contain:

```text
artifacts/bundle/manifest.json     model/data hashes, protocol, labels, sample IDs
artifacts/bundle/models/           successful candidate ONNX graphs
artifacts/bundle/data/             little-endian float32 inputs and expected logits
artifacts/host/results.json        raw host timings and predictions
artifacts/host-report/report.html  all comparisons and failures
android/app/build/outputs/apk/debug/app-debug.apk
```

Artifacts expire after 30 days; download the full bundle with the APK for permanent
reproduction. The source retains the deterministic preparation code and frozen checkpoints.
The debug APK is an internal benchmark application, not a Play Store release. It contains
ARM64 and x86_64 native ORT 1.23.2 libraries. Android 9/API 28 or later is required.

### Frozen temporal-candidate APKs

For the exact four-arm comparisons used in the new cloud experiment, download an
`android-refined-*` artifact from the [verified package run](https://github.com/lab-ambient/kerneloom/actions/runs/47302072523).
It contains `android/app/build/outputs/apk/debug/app-debug.apk` and `package.json`.
There are separate bundles for UCI HAR CNN seed 19, DSADS CNN seed 7 and DSADS CNN seed 19.
Each includes original FP32, direct dynamic INT8, direct static QDQ and the frozen temporal candidate,
with the complete labeled validation/test splits. Model selection is not rerun during packaging.

[Package hashes and native evidence](results/temporal-android/index.json) record all three builds.
The embedded manifest was byte-checked against the frozen source bundle, and all twelve native
arms passed the Android API 35 x86_64 emulator functional check. This is installation and
execution evidence, not physical-phone timing or complete-split accuracy. The same APKs contain
ARM64 libraries for the later HONOR Magic V3 comparison. Rebuild with `temporal-android.yml`
and `bundle_run_id=47287403083` while the source artifacts remain available.

## 2. Run on HONOR Magic V3 (or another compatible phone)

Download/install the APK, open **Kerneloom Bench**, and choose:

- **Quick installation check**: short functional check; explicitly marked smoke-only.
- **Run full comparison**: complete validation/test quality and five shuffled timing rounds
  (100 warm-ups and 1,000 calls per arm per round).
- **Full comparison + sustained replay**: also runs 60 seconds of saturated replay per
  successful candidate. This is a thermal/load diagnostic, not 30-minute qualification
  or a natural sensor cadence. A full 42-case bundle can take over 40 minutes in this mode.
- **Export latest report ZIP**: saves `manifest.json` and `results.json` through Android's
  document picker. The app has no internet permission and uploads nothing.

Keep the app foregrounded. Closing/recreating the activity cancels execution; partial
records are retained but are not complete comparisons. Export before replacing/uninstalling
the APK. Each CI build uses its debug signing key, so Android may require uninstalling a
previous build before installing a differently signed APK.

The app uses the Java API over native ORT/JNI, direct float buffers and one CPU thread.
Only one model session is resident at a time. It verifies SHA-256, fixed bindings, shapes,
finite outputs and numerical agreement with the corresponding host graph (atol/rtol 1e-3).
For protocol v2, numerical discrepancies reject a candidate independently of its labeled
task accuracy. The raw diagnostics are retained; such candidates cannot win selection.
No QNN libraries or NPU execution are claimed by this CPU APK.

Analyze exported JSON with the original bundle (the manifest hash must match):

```sh
PYTHONPATH=src .mobile-env/bin/python experiments/mobile/report.py \
  --bundle artifacts/bundle --results phone-export/results.json --out artifacts/phone-report
```

The actual input windows are already normalized, and the timing loop excludes copying them
into the resident input buffer. Native invocation/output allocation/disposal is timed.
Load time is separate. Reports include p50/p95/p99 and observed maximum, not a WCET bound.
Android telemetry records sampled PSS/native heap, process-lifetime VmHWM when available,
thermal status and battery temperature. These include app/data memory and are **not an
isolated model peak-RAM measurement**. Battery temperature is not CPU die temperature.
Energy and battery-life fields remain unavailable, not estimated from file size or latency.
Record the phone OS/firmware, fold/screen state, charging, ambient temperature and power mode
alongside exports. Local phone runs, cloud device runs and host runs are separate populations.

## 3. Qualcomm cloud: plan, submit, resume, collect

[Qualcomm's SDK](https://workbench.aihub.qualcomm.com/docs/hub/api.html) is pinned to
`qai-hub==0.59.0`. This implementation uses `submit_compile_job` and
`submit_inference_job(profile=True/False)`, not the removed standalone profiling API.

Open [qualcomm-device-comparison](https://github.com/lab-ambient/kerneloom/actions/workflows/qualcomm.yml):

1. Set `bundle_run_id` to a completed mobile workflow run, choose its dataset and model.
2. Set an exact available device-catalog name. The default `Samsung Galaxy S24 (Family)`
   is an example, not a guaranteed current device or an HONOR-specific measurement.
3. Choose `onnx_cpu`, `onnx_npu`, `onnx_npu_qnn_io` or `qnn_npu`; all selected arms use the same backend/options. `onnx_npu_qnn_io` is a single-option ONNX/QNN variant that keeps graph I/O quantization within QNN. Use `arm=all` for a complete model panel, or explicitly freeze one arm for an ablation.
4. Run `mode=plan`. This requires no Qualcomm credentials and submits zero jobs.
5. Add your API token as the repository Actions secret **`QAI_HUB_API_TOKEN`**; never commit it.
6. Run `mode=run`. `max_new_jobs` caps submissions (default 24); the collector watches for
   20 minutes by default. `watch_seconds` permits up to 14,400 seconds (four hours).
   A full study may need more jobs and/or multiple invocations.
7. To continue, supply the preceding Qualcomm run as `resume_run_id`, with identical bundle,
   dataset, model, arm filter, chunk size, backend and device. State and raw outputs are downloaded and reused.

For frozen temporal packages, set `bundle_artifact` explicitly (for example,
`refined-dsads-cnn-seed-19`) together with the package workflow's run ID. Otherwise the default
artifact is `mobile-${dataset}`. The bundle identity and graph hashes are checked before use.

To coalesce an existing plan, set `rechunk_quality=true` with `resume_run_id` and the new
`chunk_size`. This is allowed only before **any** quality job has been journaled. Compile/profile
job IDs, pending work and collected outputs are retained. A separate migration record stores
old/new plan hashes; quality already submitted or ambiguous submissions cause rejection.

The workflow uploads `qualcomm-state` even when a run is incomplete or a job fails. Exit 2
means pending/incomplete, not successful hardware validation. Always resume from the latest
state; do not branch two runs from an older checkpoint. Workflow concurrency serializes the
same plan, but cannot prevent a person from intentionally reusing obsolete state.

Each ready case gets one compile, five profile jobs (one identical validation input), and
chunked labeled inference over **every** validation/test window (256 windows per job by default).
`chunk_size` can be raised to 10,000, subject to a 64 MiB upload bound; this changes upload
boundaries, not graph batch size or dataset coverage. The completed original panel used whole
splits, reducing its plan from 138 to 48 jobs without reducing timing repetitions.
`plan.json` lists the exact jobs and worst-case count. Profiling does not use random inputs.
Compiled artifacts, source/output hashes, service job IDs, raw profiles and full logits are
retained. Download failures can be retried without new submissions. If a submission times
out after it may have been accepted, it is marked **ambiguous** and is not resubmitted.
Inspect the service dashboard and repair the journal with the known job ID; never blindly
clear an ambiguous record. Each state directory has an exclusive lock.

Cloud profiles contain vendor estimates (the SDK defines inference time in microseconds),
not this Android runner's p50 distribution. Reports separately expose the median/p95 of each
job's raw `all_inference_times`, retaining all samples, including initial calls. The five jobs
are not treated as independent paired trials, and the report does not award paired-round
strict wins. Requested NPU execution is not proof of full delegation:
inspect `execution_detail` compute units in each raw profile. ONNX may fall back to CPU;
QNN conversion/operator failures are retained. Source ONNX bytes and compiled artifact bytes
are distinct. An improvement from Qualcomm compilation itself is not Kerneloom originality.

The [explicit-backend study](../../docs/backend-results.md) compares frozen graphs under matched execution settings, and [the QNN I/O protocol](qnn-io-protocol.json) specifies the two-model single-option follow-up. Placement is audited for every profile, while full-data accuracy/macro F1 is checked against both the same-backend direct graph and the original CPU reference. Cloud ONNX defaults may enable HTP FP16; source recipe names do not certify the arithmetic used inside the accelerator.

The separate `qualcomm-quality-profiles.yml` workflow can read supplementary timing from
completed validation/test jobs using a completed comparison's `run_id`. It downloads existing
profiles only and submits zero hardware jobs. The original primary profile rounds and candidate
selection remain unchanged; input count and raw timing sample count are both retained without
assuming a per-input timing mapping.

As of 2026-12-03, the [official Workbench FAQ](https://workbench.aihub.qualcomm.com/docs/hub/faq.html)
states that the platform is currently free to use. An API token is an account credential,
not a purchased inference-token balance; no promotional credit code is needed for the
published free service. Account access, available devices and job limits still apply.
The separate [Qualcomm Device Cloud](https://qdc.qualcomm.com/support/faq) offers free device
minutes, including a time-limited new-user Snapdragon X Elite allocation described in its
FAQ. Other/additional minutes are requested from Devices → Request Minutes and require
approval. No specific minute allocation has been verified or claimed for this account.

Cloud results have not been generated merely by successfully generating a plan or passing
SDK-contract tests. Current account quotas, supported devices, backend versions and service
terms must be checked on the submitting account.

## Local CLI alternative

Run from the repository root; Python is only needed for offline preparation and collection:

```sh
uv venv .mobile-env --python 3.12
uv pip install --python .mobile-env/bin/python -r experiments/mobile/requirements.txt
PYTHONPATH=src .mobile-env/bin/python experiments/sequence-models/prepare.py \
  --dataset uci-har --out artifacts/mobile-source
PYTHONPATH=src .mobile-env/bin/python experiments/mobile/prepare.py \
  --source artifacts/mobile-source --out artifacts/bundle
.mobile-env/bin/python experiments/mobile/cloud.py devices
.mobile-env/bin/python experiments/mobile/cloud.py plan --bundle artifacts/bundle \
  --out artifacts/cloud --device 'Samsung Galaxy S24 (Family)' --backend onnx_cpu
.mobile-env/bin/python experiments/mobile/cloud.py run --bundle artifacts/bundle \
  --out artifacts/cloud --device 'Samsung Galaxy S24 (Family)' --backend onnx_cpu \
  --max-new-jobs 24 --watch-seconds 1200
.mobile-env/bin/python experiments/mobile/report.py --bundle artifacts/bundle \
  --cloud artifacts/cloud --out artifacts/cloud-report
```

Use the SDK's account configuration or `QAI_HUB_API_TOKEN` in the process environment.
The job planner/collector uses POSIX file locking and is tested on Linux/macOS. Use the
GitHub workflow from other platforms. Keep bundle/output directories distinct; builders
and report generators refuse to overwrite previous studies.

For a local Android build, install JDK 17, Gradle 8.11.1 and Android SDK 35, then:

```sh
gradle -p android -PbundleDir="$PWD/artifacts/bundle" :app:assembleDebug
```

The CI pins the same tool versions. The [research roadmap](../../docs/sensor-deployment-research.md)
contains the additional measurement, causal-policy and MCU work that remains outside this harness.
