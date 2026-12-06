# Prospective MHEALTH confirmation

The protocol and workflow were frozen at commit `2271a95` before training or inspecting results. This is a new dataset for this project, **not an externally conducted study**. The compression algorithm remains `ca54c34`; no MHEALTH-driven retuning or device-driven reselection is permitted. Training subjects 1–6, calibration 7, validation 8 and test 9–10 are disjoint. Training-only normalization uses all 23 recorded channels; 128-sample nonoverlapping windows exclude null and mixed labels.

The fixed four-model host result is mixed:

| Model | Layerwise bytes | Tuned ORT bytes | Held-out result |
| --- | ---: | ---: | --- |
| CNN seed 43 | 49,820 | 72,480 | Both pass; layerwise 31.26% smaller |
| CNN seed 73 | 60,043 | 72,483 | Both fail; every arm fails the quality gate |
| TCN seed 43 | 72,481 | 72,481 | Tie; both select the same direct FP16 storage control |
| TCN seed 73 | 52,089 | 52,089 | Tie; both select the same direct INT8 control |

Search wall time was not matched: layerwise took 1.124–1.815 seconds and tuned ORT 1.009–1.727 seconds across these four hosted-runner cases. The same maximum candidate budget does not imply identical search cost.

Only **one of four** models shows a quality-passing size advantage over tuned ORT. This materially narrows the earlier reused-dataset exploratory result. A size advantage alone is not a mobile usefulness result, and these small graphs save only 22,660 bytes in the winning host case. Relative quality gates are not minimum task usefulness criteria; inspect the absolute accuracy and class-specific failures in the raw results.

`results.json`, `training-results.json` and `complete-results.json.gz` retain every arm, metrics, split hashes and search failures. Artifacts come from [the frozen GitHub run](https://github.com/lab-ambient/kerneloom/actions/runs/47700938575). The workflow fixes Samsung Galaxy S24 (Family), ONNX CPU, all five arms including FP32 reference, full validation/test inference and five profile rounds. Device acceptance requires passing test quality, at least 10% smaller and at least 5% faster in **every** round than a passing tuned ORT control. Host-failed choices are still sent to hardware and cannot be replaced after seeing results.

Device confirmation is pending; no real-device gain is claimed here yet. Vendor profile timing is not sensor-to-prediction latency; energy remains unmeasured. The raw runner's warmup/repeat metadata does not override the vendor profiler's own execution controls.

Data: Banos, O., Garcia, R., and Saez, A. (2014), [MHEALTH, UCI](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), DOI 10.24432/C5TW22, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our normalization, windowing and subject splits are described above. Downloaded source hashes are recorded; raw recordings and trained weights are not committed.
