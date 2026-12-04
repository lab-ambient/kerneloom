# Mobile experiment harness: Linux reference results (protocol v2)

**These are Linux host measurements, not HONOR, Android NPU or Qualcomm cloud results.**

[Source GitHub Actions run](https://github.com/lab-ambient/kerneloom/actions/runs/47277840453) · [Protocol](https://github.com/lab-ambient/kerneloom/blob/bfb2491086e5d5bab186fbc82dcdd2afc580ed6b/experiments/mobile/protocol.json) · [Reproduction and APK guide](../experiments/mobile/README.md)

Protocol v2 uses matched reduced-range (7-bit range, INT8 storage) weights for all quantized controls and weighted candidates. Historical protocol-v1 records are retained [separately](mobile-host-results.md). Native CPU candidates exceeding host numerical tolerance are conservatively excluded by the reporting safeguard introduced after cross-platform validation. This is exploratory engineering evidence; zero host exclusions do not establish Android parity.

Twelve frozen classifiers × seven fixed recipes = 84 planned cases. Every candidate failure is retained. Selection uses validation only; test outcomes cannot change it. The direct control is a fixed three-recipe pool, not the earlier 12-recipe tuned-ORT study. Public test subjects were used in earlier studies.

The table shows validation-selected deployments. A faster candidate that fails held-out quality is not a successful deployment. All per-case metrics, confusion matrices, raw timing samples and bundle manifests are linked below.

| Dataset / model | Direct recipe | Selected recipe | Direct / selected p50 | Size reduction | Selected test gate | Strict exploratory win |
| --- | --- | --- | ---: | ---: | --- | --- |
| uci-har / attention-seed-19 | direct_dynamic_int8 | direct_dynamic_int8 | 1.000× | 0.00% | PASS | NO |
| uci-har / attention-seed-7 | direct_dynamic_int8 | direct_dynamic_int8 | 1.000× | 0.00% | PASS | NO |
| uci-har / cnn-seed-19 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | PASS | NO |
| uci-har / cnn-seed-7 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | PASS | NO |
| uci-har / tcn-seed-19 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | PASS | NO |
| uci-har / tcn-seed-7 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | PASS | NO |
| dsads / attention-seed-19 | direct_dynamic_int8 | direct_dynamic_int8 | 1.000× | 0.00% | PASS | NO |
| dsads / attention-seed-7 | direct_dynamic_int8 | direct_dynamic_int8 | 1.000× | 0.00% | PASS | NO |
| dsads / cnn-seed-19 | fp32 | weighted_fp32 | 1.236× | 47.12% | FAIL | NO |
| dsads / cnn-seed-7 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | PASS | NO |
| dsads / tcn-seed-19 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | FAIL | NO |
| dsads / tcn-seed-7 | direct_static_qdq | direct_static_qdq | 1.000× | 0.00% | FAIL | NO |

**72/84 cases executed; 12 retained failures. 0 numerically incompatible cases excluded. 0 strict exploratory wins among the 12 selected model comparisons.**

Strict exploratory wins require at least 10% smaller ONNX files, greater than 1.05× speedup in all five validation timing rounds, and passing clean test quality for both selected candidates. This is not independent held-out timing confirmation. Linux CPU frequency/scheduling are uncontrolled. No energy, battery, peak-RAM or physical sensor end-to-end benefit is established.

- uci-har: [all 42 cases](../experiments/mobile/results/v2/host-uci-har.json), [lossless raw evidence](../experiments/mobile/results/v2/host-uci-har.raw.json.gz).
- dsads: [all 42 cases](../experiments/mobile/results/v2/host-dsads.json), [lossless raw evidence](../experiments/mobile/results/v2/host-dsads.raw.json.gz).
