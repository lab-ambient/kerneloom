# Kerneloom Bench for Android

A standalone CPU benchmark APK using native ONNX Runtime 1.23.2 through its Java/JNI API.
No Python, network access or cloud account is required on the phone.

Use [GitHub Actions](https://github.com/lab-ambient/kerneloom/actions/workflows/mobile.yml)
to build the app with complete HAR/DSADS comparison bundles. See the
[experiment guide](../experiments/mobile/README.md) for APK downloads, phone operation,
report exports, reproducible builds and precise measurement boundaries.

The APK is a benchmark harness, not the production Ambit Android runtime. Its CPU runs
must not be presented as NPU measurements. Qualcomm cloud execution is provided separately
by `experiments/mobile/cloud.py`.
