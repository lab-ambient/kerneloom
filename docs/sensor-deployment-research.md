# Toward measured continuous sensor deployment

Status: research plan, 2026-12-03. The [Android CPU and Qualcomm experiment harness](../experiments/mobile/README.md) is now implemented; phone/NPU results remain pending actual execution. **These are proposed capabilities and experiments, not
implemented backends or new performance results.** This plan reprioritizes future work;
the existing public results remain unchanged.

## Decision and evidence

Kerneloom currently provides bounded, auditable CPU ONNX optimization. Its deployment
workflow is useful, but a new quantization algorithm, general superiority over tuned ORT,
and wearable energy savings have not been established.

- [Structural study](sequence-results.md): 1 strict win in 24 model/platform cases;
  Linux 0/12. The narrow positive case is 39.87% smaller and 7.40% lower p50 latency.
- [Mixed precision](mixed-precision-results.md): no demonstrated advantage over the
  matched direct dynamic-INT8 control on the six DSADS models.
- Model bytes are not peak RAM, firmware flash, or energy. FP16 storage uses FP32 compute.
- Current timing excludes acquisition, window construction and preprocessing. Existing
  desktop measurements do not establish sustained mobile or MCU behavior.
- These checkpoints are small trained classifiers, not established foundation encoders.

"Hardware-aware Sensor Intelligence Compiler" is a long-term research direction. Do not
use it as a current capability claim before target lowering, executable artifacts and
target-specific validation exist. Adding a hardware description to a search loop does not
itself establish algorithmic novelty.

## First target: Android ARM64, then additional devices

The first planned physical target is an **HONOR Magic V3**. Its [official specification](https://www.honor.com/my/phones/honor-magic-v3/spec/)
lists Snapdragon 8 Gen 3. Verify the actual OS, ABI, firmware, runtime and accessible
accelerators on the connected device; a product specification is not an execution test.

Start with native ORT CPU, batch 1, fixed shapes and existing frozen ONNX graphs. Add QNN
HTP only after a backend capability probe succeeds. QNN is a separate backend with
conversion and operator constraints; do not assume the desktop dynamic-INT8 graph runs
on the NPU. Log delegated operators and CPU fallback; report fully delegated, hybrid and
CPU cases separately. [ORT QNN documentation](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)
describes backend requirements and disabling CPU fallback for compatibility checks.

The initial deliverable is an Android benchmark application with a native runner and
exportable JSON records, not a Python installation on the phone. Replay public sensor
traces first. A phone IMU is not interchangeable with all five DSADS body locations;
live capture is a separate data/placement validation task.

| Access route | Useful role | Evidence boundary |
| --- | --- | --- |
| Local Magic V3 | Repeatable replay, native timing, memory, sustained load, available thermal telemetry | Record screen, fold state, charging, battery, ambient conditions and OS background load; no automatic calibrated energy measurement |
| [Qualcomm AI Hub Workbench](https://aihub.qualcomm.com/) | Compile/profile/run supported models on hosted Qualcomm devices; expand chip coverage | Account and current device catalog required; inspect exported metric definitions; cloud profiles do not prove local phone battery life |
| [Android Device Streaming](https://developer.android.com/studio/run/android-device-streaming) | Remote physical Android devices through Android Studio/ADB | Select physical devices; quotas and availability apply; fixed environmental/power control is not assumed |
| [Firebase Test Lab](https://firebase.google.com/docs/test-lab/android/get-started) | Instrumented APK runs across physical-device configurations | Distinguish physical from virtual devices and record test limits; not an external power meter |
| [AWS Device Farm](https://docs.aws.amazon.com/devicefarm/latest/developerguide/remote-access.html) | Physical phone sessions, APK upload and Android Device Connect | Service access and quotas required; verify permitted workload duration and profiling access |

No cloud jobs or paid resources have been provisioned for this plan. The preferred order
is local phone, then Qualcomm-hosted devices for model profiling, then a general device
farm if compatibility coverage is needed. Cloud compilation gains belong to the backend;
compare Kerneloom and direct submission using the same backend and settings.

Raspberry Pi remains a useful later Linux ARM target, not a prerequisite purchase. MCU
support is a separate milestone: model conversion, supported kernels, static allocation,
firmware integration and board measurements are required. [TFLite Micro](https://github.com/tensorflow/tflite-micro)
and [ExecuTorch backends](https://docs.pytorch.org/executorch/stable/backends-overview.html)
are integration candidates, not capabilities already present in Kerneloom. A successful
Android run does not establish Cortex-M, ESP32 or nRF54 support.

## What must be measured

Every metric needs units, scope, collection method, sampling rate, uncertainty where known,
and an unavailable reason. Missing measurements are null, never inferred from file bytes.

| Metric | Required definition |
| --- | --- |
| Artifact storage | Model, compiled backend cache, runtime libraries and full installed application separately; MCU flash from the linked firmware/map, not ONNX bytes |
| Memory | Fresh-process baseline and peak during load and replay; identify RSS/PSS, native heap or sampled watermark; sample peaks can miss transients; accelerator allocations may be invisible |
| Latency | Cold session creation, warmed inference, and replay input-to-output latency separately; include preprocessing, gate, copies, cache and scheduling in the last metric |
| Continuous sensing delay | Include window accumulation and event-onset-to-output delay, with a declared event definition; replay is not physical sensor acquisition |
| Tail behavior | Raw samples, p50/p95/p99, observed maximum and deadline-miss rate; an observed maximum is not a worst-case execution-time guarantee |
| Energy | Integrate measured power over a declared interval; publish total and, separately, idle-adjusted values with instrument/rail scope; counters or modeled estimates must be labeled |
| Adaptive efficiency | Joules per minute of sensed stream and deadline-qualified event quality, as well as energy per actual model call; fewer calls need not reduce whole-device energy |
| Sustained operation | Initial and steady-state performance, thermal status/available temperature source, clock telemetry if exposed, and throttling over a declared duration |
| Battery | Runtime projections only with explicit whole-system assumptions; actual battery-life claims require a controlled discharge experiment |

Plan at least five interleaved sessions per comparison, with randomized arm order, recorded
cool-down criteria and 30-minute sustained runs where the device/service allows. Freeze
these choices before testing; report shorter runs and unavailable signals explicitly.
Keep instrumented measurement separate from low-overhead timing and quantify profiler cost.
For the phone, use a fixed fold/screen state and power mode. USB charging changes power
conditions; a plugged-in run is not a battery-discharge experiment.

## Primary research hypothesis: avoid redundant continuous inference

**Hypothesis, not a promised result:** a causal sensor-change gate with a maximum refresh
interval can reduce total continuous-stream compute at a fixed event-quality and delay
budget better than fixed-rate inference. It should work with existing models without
large retraining. Skipping computation is established prior art, including
[Skip RNN](https://arxiv.org/abs/1708.06834); a threshold gate alone is not a novel algorithm.

Initial mechanism:

1. Consume only samples available at the current timestamp. Maintain a bounded per-stream
   ring buffer and inexpensive, training-normalized change statistics per modality.
2. Run inference on startup, significant change, maximum cache age, or changed input
   validity. Otherwise reuse the previous prediction with its original timestamp and age.
3. Reset or invalidate state on stream discontinuity, timestamp reversal, model/policy
   change and modality loss. Do not fabricate a valid prediction for all-missing input.
4. Tune thresholds and refresh intervals on validation recordings under quality and delay
   constraints. On invalid policy/state, use a documented full-rate or unavailable path.
5. Count the gate, buffer updates, preprocessing and copies in resource measurements.

Cache freshness is a policy bound, not a guarantee of detecting an unseen event. Drift
and brief transitions can defeat a gate; evaluate them explicitly. The first version
changes inference cadence, not physical sensor sampling rate, and cannot claim sensor
power savings from that alone.

Required controls on identical models and traces:

- Full-rate FP32 and strongest feasible direct-ORT quantized model.
- Fixed-rate decimation with cached predictions, sweeping the same quality/delay budgets.
- A simple change-threshold gate with the same refresh rule.
- Proposed policy; ablations without modality-specific statistics and without refresh.
  Unsafe ablations run only on recorded data, not a deployed application.

If the proposed policy cannot beat the simple gate or fixed-rate Pareto frontier, publish
that result and keep the simple policy. Do not call fewer model invocations a speedup
unless measured total compute or energy improves.

## Deeper optimization, separately gated

**Exact overlap reuse** is a second hypothesis: for supported streaming Conv1D blocks,
reuse overlapping activation work instead of recomputing every window. This potentially
changes executed work without approximate prediction skipping. Define graph eligibility,
receptive-field state and reset rules first. Window-local padding, normalization, pooling,
stride alignment and attention can invalidate reuse. A causal reformulation of a
noncausal model is a different model, not an equivalent rewrite.

Require full-versus-streamed output agreement within declared numeric tolerances across
random inputs, boundaries, gaps and long traces; measure extra state RAM and copy cost.
Reject unsupported graphs. Research existing streaming inference before making any
originality claim. Do not begin general kernel generation until one measured bottleneck
and an equivalent target-specific implementation justify it.

**Hardware-informed rank/precision allocation** follows profiling: keep a measured table
of supported operator/shape/dtype combinations, lowerings, fallback and conversion costs;
use it to prune illegal or clearly unhelpful candidates, then measure complete graphs.
Do not sum isolated kernel times and present the sum as end-to-end latency. Compare equal
attempt budgets and separately report total search wall time and device minutes.
The current all-layer energy sweep is not layer-wise rank allocation.
[HAQ](https://arxiv.org/abs/1811.08886) already established hardware-feedback mixed-precision
search; [MCUNetV2](https://arxiv.org/abs/2110.15352) demonstrates that memory-aware execution
scheduling also has substantial prior work. These are research references, not claimed
like-for-like sensor benchmark competitors.

## Data, controls and release gates

Keep the existing HAR/DSADS studies as regression and negative evidence. Do not concatenate
shuffled activity windows and call the result a realistic continuous-transition dataset.
Use original timestamped recordings with transition annotations. [OPPORTUNITY](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition)
is a candidate: its daily-living recordings include wearable, object and ambient signals
and temporally unfolding activities. Audit channel selection, license, missing values,
timestamps and annotation semantics before freezing a study.

- Split subjects/sessions before constructing windows. Never interpolate or normalize
  using future samples or held-out recordings. Document causal imputation and warm-up.
- Freeze model hashes, full recording IDs, thresholds, event-matching rules, search budget,
  device configuration and metrics before opening the test split. Use a second independent
  cohort before claiming generality; OPPORTUNITY alone has limited subject coverage.
- Evaluate macro F1, per-class recall, event recall, false events per hour, missed events,
  and event-delay distributions. Report delay alongside missed events, not only for easy
  detected cases. Preserve null/background periods and report their contribution.
- Bootstrap recordings/subjects, not correlated overlapping windows. Separate variation
  across training seeds, test subjects and repeated hardware sessions.
- Publish every model/device outcome, raw measurements and failures. Report the fraction
  of feasible wins and full Pareto plots; do not average across incompatible metric scopes.

Suggested go/no-go targets, **not observed results or a frozen protocol**: at least 20%
lower total pipeline CPU time per minute versus the best validation-selected simple policy,
at no more than 1 percentage point macro-F1 loss and 2 points event-recall loss. Freeze a
task-specific event-delay budget before evaluation. Require improvement beyond measurement
uncertainty, bounded memory and replication across two model families and an independent
recording cohort. Energy requires a separate measured-energy gate; meeting the CPU target
does not meet it. If these conditions fail, narrow or stop the research claim.

## Kerneloom and Ambit responsibilities

Kerneloom should own offline graph candidates, backend capability records, trace-based
policy search, validation, and versioned deployment plans with model/data/runtime hashes.
Ambit should eventually execute supported plans in native code with bounded per-stream
state, explicit timestamps, freshness/validity outputs, reset semantics and telemetry.
This needs a versioned extension and conformance vectors; the current package/runtime
does not already provide this scheduler or Android integration.

The native inference path should use typed buffers; JSON remains a control/reporting
interface. Ambit's existing benchmark shows JSON overhead is material for these small
models. Android acquisition and lifecycle handling belong to an explicit adapter.

## Delivery order

| Priority | Deliverable | Completion evidence |
| --- | --- | --- |
| P0 | Android CPU replay runner, hardware fingerprint and metric schema | Same frozen models/inputs as direct ORT, numerical checks, raw phone records, timing/memory scope audit |
| P0 | Sustained and energy measurement protocol | Thermal/latency traces; actual energy data only where instrumentation is available; unavailable fields explicit |
| P1 | Causal adaptive-inference study | Frozen continuous-data protocol and simple baselines; all quality, delay and compute outcomes |
| P1 | Qualcomm profiling adapter and capability probe | Supported graph execution verified, delegation/fallback recorded, comparison against direct same-backend compilation |
| P1 | Eligible Conv1D overlap-reuse prototype or layer/rank allocation | Choose from measured bottlenecks; semantic tests, state-memory budget and independent hardware results |
| P2 | Ambit native policy integration | Shared contract, reset/failure conformance, APK/native package and complete pipeline evaluation |
| P2 | One MCU backend and board | Actual firmware, allocation/flash evidence and physical-board measurements before extending the platform matrix |

Start with the Android runner and a modest continuous-data pilot. Freeze the confirmatory
protocol after the development pilot, on different held-out recordings. Do not promise
all six hardware families or compiler-level originality as the first release.
