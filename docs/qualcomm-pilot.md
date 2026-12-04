# First Qualcomm real-device pilot

**Status: pilot completed; the [full 48-job panel is now published](qualcomm-results.md).**

[Pilot workflow](https://github.com/lab-ambient/kerneloom/actions/runs/47282454296) · [Full-panel continuation](https://github.com/lab-ambient/kerneloom/actions/runs/47286680260) · [Raw evidence](../experiments/mobile/results/qualcomm-pilot/summary.json)

Qualcomm-hosted Samsung Galaxy S24 (Family), Snapdragon 8 Gen 3, Android 14. UCI HAR CNN seed 7. All reported execution-detail layers used CPU. This is not an emulator, an NPU benchmark, or an HONOR Magic V3 measurement. The Qualcomm-managed runtime must not be assumed identical to the pinned local ORT version.

Six compile jobs and six profiling jobs succeeded. The ordinary-SVD candidate remains an ineligible build failure. The pilot deliberately stopped at 12 service jobs out of the 138-job fixed plan; exit code 2 marks an incomplete comparison, not a failed device job. The continuation reuses these job IDs instead of resubmitting them.

| Recipe | Vendor estimated inference (µs), one job | Compiled bytes |
| --- | ---: | ---: |
| fp32 | 52 | 203675 |
| direct_dynamic_int8 | 53 | 202437 |
| direct_static_qdq | 31 | 51794 |
| weighted_fp32 | 39 | 90880 |
| weighted_dynamic_int8 | 40 | 89652 |
| weighted_static_qdq | 33 | 26484 |

Each profile uses the same single validation window. Values above are the vendor’s `estimated_inference_time`, not our measured p50 or a five-round aggregate. Raw profiles retain the service timing samples, load-time and memory fields, and operator placement. The fastest estimate here is the direct static-QDQ control; this pilot does not establish a Kerneloom advantage.

The full continuation added four profile jobs per candidate and all validation/test windows. See the complete report for target task quality, five-job timing distributions, and the direct-QDQ selection. This pilot table is preserved as historical evidence. No energy or battery measurements are available.
