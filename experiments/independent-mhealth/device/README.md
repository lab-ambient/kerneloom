# Galaxy S24 family CPU · 0 of 4 met the combined target

[Device run 47713567749](https://github.com/lab-ambient/kerneloom/actions/runs/47713567749) completed all 20 frozen arms and 100 CPU profiles. We reanalyzed the archived run without retraining or changing the selected models. See the [frozen protocol](../protocol.json), [analysis plan](../device-analysis.json) and [dataset attribution](../README.md).

Both arms had to pass held-out quality against the device reference. Layerwise also needed at least 10% smaller portable size and at least 5% lower latency in **each** of five rounds. Timing uses every raw sample in each profile. Values below are medians of five round medians, in microseconds.

| Model | Layerwise | Tuned ORT | Portable size reduction | Test quality | Faster rounds |
|---|---:|---:|---:|---|---:|
| CNN 43 | 63 | 36 | 31.26% | Both passed | 1/5 |
| CNN 73 | 49 | 47 | 17.16% | Both failed | 2/5 |
| TCN 43 | 101 | 80 | 0% | Both passed | 1/5 |
| TCN 73 | 103 | 70 | 0% | Both passed | 0/5 |

For CNN 43 the compiled size fell 35.70%. The layerwise and control test logits exceeded host tolerance in 834 and 542 scalar entries respectively. The task quality gate uses predictions against a device reference. Passing it does not establish numerical parity.

Both TCN pairs had identical portable SHA-256 hashes. Even these controls showed timing differences. The cloud request targeted a device family. Physical unit, temperature, clocks and load were uncontrolled. The observations cannot establish a causal slowdown or speedup. Energy and end-to-end latency were unmeasured.

## Offline replay

From the repository root with Python and NumPy installed, use a new output path.

```sh
D=experiments/independent-mhealth
python "$D/device_report.py" --replay "$D/device" --out replay-s24
diff "$D/device/summary.json" replay-s24/summary.json
```

The archive includes the frozen manifest, per-example predictions, host mismatch counts and raw profile traces. Replay recomputes quality and timing from these records. It does not rerun inference or reconstruct original logits. The [summary](summary.json) retains all controls and vendor estimates.
