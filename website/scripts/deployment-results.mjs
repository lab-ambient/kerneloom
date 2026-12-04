import fs from "node:fs";
import crypto from "node:crypto";
const source = "../experiments/dsads/";
const v1 = JSON.parse(
  fs.readFileSync(source + "results-int8-macos.json", "utf8"),
);
const v2 = JSON.parse(
  fs.readFileSync(source + "results-storage-macos.json", "utf8"),
);
const linux = JSON.parse(
  fs.readFileSync(source + "results-storage-linux.json", "utf8"),
);
const evidenceFiles = [
  "results-int8-macos.json",
  "results-storage-macos.json",
  "results-int8-linux.json",
  "results-storage-linux.json",
  "protocol.json",
  "protocol-storage.json",
];
const passed = v2.runs.filter(
  (r) => r.test_quality_pass && r.test_resource_pass,
).length;
const unchanged = v2.runs.filter(
  (r) => r.results.kerneloom_selected?.task.accuracy_delta === 0,
).length;
const reductions = v2.runs
  .filter((r) => r.results.kerneloom_selected)
  .map(
    (r) =>
      100 * (1 - r.results.kerneloom_selected.bytes / r.results.ort_fp32.bytes),
  );
fs.mkdirSync("public/data", { recursive: true });
for (const f of evidenceFiles)
  fs.copyFileSync(source + f, "public/data/dsads-" + f);
let md = `# Deployment results: smaller files, measured CPU gains

## macOS ARM: half the file, FP32 compute

**${Math.min(...reductions).toFixed(1)}–${Math.max(...reductions).toFixed(1)}% smaller ONNX files, unchanged test accuracy in ${unchanged}/${v2.runs.length} models.** Kerneloom selected FP16 weight storage with FP32 compute for all six trained sensor classifiers. ${passed}/${v2.runs.length} independent measurements met the declared ≤5% latency-regression budget; one missed it at 5.2%. This is a deployment-file advantage, not a universal speedup or RAM reduction.

The INT8-only search found no budget-compliant candidate in ${v1.runs.length}/${v1.runs.length} ARM runs. The search including FP16 storage selected a smaller representation under the same validation budgets. **A manually configured identical storage transform produces the same graph.** Kerneloom automates candidate comparison, policy checks and evidence capture; it does not claim a uniquely faster kernel.

## All six model runs

Data: UCI Daily and Sports Activities, 19 classes, 2,280 test windows from two held-out subjects. Two feature-MLP sizes × three training seeds. The storage and INT8-only protocols share test subjects; this comparison is not an independent external test.

| Model / seed | FP32 bytes | Selected bytes | File reduction | Test accuracy before → after | FP32 p50 ms | Selected p50 ms | Latency change | Independent budget |
|---|---:|---:|---:|---|---:|---:|---:|---|
`;
for (const r of v2.runs) {
  const a = r.results.ort_fp32,
    b = r.results.kerneloom_selected;
  md += `| ${r.architecture.slice(1, -1).join("→")} / ${r.seed} | ${a.bytes.toLocaleString("en-US")} | ${b.bytes.toLocaleString("en-US")} | ${(100 * (1 - b.bytes / a.bytes)).toFixed(2)}% | ${(a.task.candidate.accuracy * 100).toFixed(3)}% → ${(b.task.candidate.accuracy * 100).toFixed(3)}% | ${a.isolated_measurement.p50_ms.toFixed(6)} | ${b.isolated_measurement.p50_ms.toFixed(6)} | ${((r.test_latency_ratio - 1) * 100).toFixed(2)}% | ${r.test_quality_pass && r.test_resource_pass ? "Pass" : "FAIL"} |\n`;
}
md += `
Positive latency change means slower; negative means faster. Microsecond differences are noisy. **The 128→64 / seed 19 run failed independent confirmation at 5.2% regression**, despite passing validation. Its threshold was not loosened and the run was not discarded. Size reduction does not imply acceleration. All storage candidates also passed the default validation fidelity limits (relative L2 ≤0.1, cosine ≥0.99); classification results are not being used to disguise failure of those limits.

## Optimization capabilities

1. An optional **FP16 weight-storage candidate**, with explicit Cast back to FP32. The graph remains portable standard ONNX. ORT may fold the constant conversion at load time; compute is not assumed to be FP16.
2. **Deployment budgets**: minimum file reduction and maximum p50 regression alongside a declared quality policy.
3. **Explicit classification gates**: accuracy, macro F1 and per-class recall on validation labels. Default numerical fidelity selection remains available and unchanged.
4. Repeated timing summaries, all candidate decisions, and independent post-selection task/resource confirmation.

The scope is deliberately specific: smaller files that can fit a distribution or storage budget while preserving measured task quality. Peak RAM was roughly unchanged and sometimes higher; we do not advertise memory savings. Startup and energy were not measured.

## Full execution-path comparisons

Every baseline below uses the same reference weights for its model/seed and the same preprocessed inputs. ORT FP32, direct INT8 and direct storage are all retained. Speedup is baseline p50 ÷ row p50; below 1× means slower. The matched direct-storage and Kerneloom artifacts are byte-identical, so their timing differences are measurement noise.

`;
const names = {
  ort_fp32: "ORT FP32",
  ort_dynamic: "Direct ORT dynamic INT8",
  ort_static: "Direct ORT static INT8",
  direct_fp16_storage: "Direct FP16 storage / FP32 compute",
  kerneloom_selected: "Kerneloom selected",
};
for (const r of v2.runs) {
  const ref = r.results.ort_fp32;
  md += `### ${r.architecture.slice(1, -1).join("→")} / seed ${r.seed}

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
`;
  for (const [key, value] of Object.entries(r.results)) {
    const m = value.isolated_measurement;
    md += `| ${names[key]} | ${(value.task.candidate.accuracy * 100).toFixed(3)}% | ${value.task.candidate.macro_f1.toFixed(6)} | ${value.bytes.toLocaleString("en-US")} | ${m.p50_ms.toFixed(6)} | ${m.p95_ms.toFixed(6)} | ${(ref.isolated_measurement.p50_ms / m.p50_ms).toFixed(2)}× | ${(m.process_peak_rss_bytes / 1048576).toFixed(2)} |\n`;
  }
  md += `\nSelection used validation subject 6; final metrics above use subjects 7–8. Test accuracy delta: ${(r.results.kerneloom_selected.task.accuracy_delta * 100).toFixed(3)} percentage points. Direct storage matches selected recipe hash: **${r.direct_storage_matches_recipe}**.\n\n`;
}
md += `## Protocol and reproducibility

Recorded December 3, 2026. Training subjects 1–4 (4,560 windows), calibration subject 5 (1,140), validation subject 6 (1,140), test subjects 7–8 (2,280). Each raw 125×45 window becomes mean/std/min/max/RMS per channel (225 features). Scaling fits training data only; saved scaler parameters are required for deployment. Inference timing excludes feature extraction and scaling.

Two fixed MLP architectures, seeds 7/19/43, 40 epochs, no hyperparameter search. Convergence warnings are retained. The 84.7–86.3% test accuracy range is not SOTA or a foundation-model claim. The INT8-only and storage-inclusive protocols were each committed before their corresponding runs. The storage protocol was defined after observing INT8 validation latency failures. It uses the same trained references, acceptance budgets and already-evaluated test subjects. Independent external validation remains outside this study.

Acceptance: at most 1 percentage point accuracy and macro-F1 loss; 5 percentage points per-class recall loss; at least 10% smaller file; at most 5% p50 regression. All classes must have validation support. Exact discrete output agreement is mandatory. Classification selection explicitly uses a different quality policy from numerical fidelity; both metrics remain reported.

Each inference path has a fresh Python process, one CPU thread, five rounds of 100 warmup and 1,000 measured calls. p50/p95 are medians of the five round summaries. Path order is seeded and shuffled. Peak RSS includes Python, library imports, input arrays, graph loading and inference; it is **not model-only memory**. CPU scheduling is uncontrolled, no confidence interval is claimed, and sub-microsecond differences cannot establish a reliable speed advantage.

Environment: ${v2.environment.cpu}, ${v2.environment.platform}, Python ${v2.environment.python}, ORT ${v2.environment.onnxruntime}, NumPy ${v2.environment.numpy}, scikit-learn ${v2.environment.sklearn}.

~~~sh
uv sync --locked
uv run --with-requirements experiments/dsads/requirements.txt python experiments/dsads/run.py --out artifacts/dsads-v1
uv run --with-requirements experiments/dsads/requirements.txt python experiments/dsads/storage_followup.py --previous artifacts/dsads-v1 --out artifacts/dsads-v2
~~~

[Full source and methodology](https://github.com/lab-ambient/kerneloom/tree/main/experiments/dsads) · [Use deployment policies](cli.md#explicit-deployment-policies) · [UCI HAR results](benchmarks.md)

## Download the evidence

`;
for (const f of evidenceFiles) {
  const hash = crypto
    .createHash("sha256")
    .update(fs.readFileSync(source + f))
    .digest("hex");
  md += `- [${f}](/kerneloom/data/dsads-${f}) — SHA-256: <code>${hash}</code>\n`;
}
md += `
Results include every candidate, validation gates, confusion matrices, test accuracy/F1, five timing rounds, file hashes, and process-memory records. The original failed INT8 search is retained.

Data attribution: Billur Barshan and Kerem Altun (2010), [UCI Daily and Sports Activities, DOI 10.24432/C5C59F](https://doi.org/10.24432/C5C59F), CC BY 4.0. No OpenVINO, TensorRT or ExecuTorch superiority was tested or implied.
`;
let linuxSection = `## Linux x86_64: INT8 gains on the larger models

The same fixed protocol was reproduced in [GitHub Actions](https://github.com/lab-ambient/kerneloom/actions/runs/47245807625). Three 225→512→256→19 models selected dynamic INT8: **74.5% smaller files and 9.5–21.4% lower p50 latency than optimized ORT FP32** in the storage-inclusive protocol. All three passed the declared independent task and resource budgets. Accuracy changes were 0, +0.132 and −0.044 percentage points for seeds 7/19/43. These are per-model results on one hosted runner, not a confidence interval or a guarantee across devices.

Two smaller models selected FP16 storage and passed independent confirmation; the third returned **no feasible candidate** because validation timing exceeded the budget. That refusal stays in the results even though a subsequent direct-storage measurement was within budget. Selection is not changed after seeing test results.

Direct ORT dynamic INT8 produces the same graph as the selected INT8 recipe. **The speedup is over ORT FP32, not over an equivalent direct INT8 call.** Kerneloom's added value is comparing recipes and enforcing explicit deployment budgets. The ARM results below choose a different representation because INT8 did not meet that device's latency budget.

| Model / seed | Selection | File reduction | Test accuracy before → after | FP32 p50 ms | Selected p50 ms | Speedup vs FP32 | Independent budget |
|---|---|---:|---|---:|---:|---:|---|
`;
for (const r of linux.runs) {
  const a = r.results.ort_fp32,
    b = r.results.kerneloom_selected;
  linuxSection += `| ${r.architecture.slice(1, -1).join("→")} / ${r.seed} | ${r.selection.selected ?? "No feasible candidate"} | ${b ? (100 * (1 - b.bytes / a.bytes)).toFixed(2) + "%" : "—"} | ${(a.task.candidate.accuracy * 100).toFixed(3)}% → ${b ? (b.task.candidate.accuracy * 100).toFixed(3) + "%" : "—"} | ${a.isolated_measurement.p50_ms.toFixed(6)} | ${b ? b.isolated_measurement.p50_ms.toFixed(6) : "—"} | ${b ? (1 / r.test_latency_ratio).toFixed(2) + "×" : "—"} | ${b ? (r.test_quality_pass && r.test_resource_pass ? "Pass" : "FAIL") : "Not selected"} |\n`;
}
linuxSection += `
The Linux run trained its own references from the same data, split, seeds and epoch count; floating-point/library differences mean its weights and scores are not identical to the macOS run. It is a protocol reproduction, not a same-binary cross-device comparison. The first INT8-only search already selected all three larger models; storage adds useful coverage for smaller models. The hosted runner's CPU model was not captured (the platform processor string was empty). Environment: ${linux.environment.platform}, Python ${linux.environment.python}, ORT ${linux.environment.onnxruntime}. No CPU-model-specific claim is made.

`;
let linuxDetails = "## Linux: all execution paths\n\n";
for (const r of linux.runs) {
  const ref = r.results.ort_fp32;
  linuxDetails += `### Linux ${r.architecture.slice(1, -1).join("→")} / seed ${r.seed}

| Path | Test accuracy | Macro F1 | Bytes | p50 ms | p95 ms | Speedup vs FP32 | Whole-process peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
`;
  for (const [key, value] of Object.entries(r.results)) {
    const m = value.isolated_measurement;
    linuxDetails += `| ${names[key]} | ${(value.task.candidate.accuracy * 100).toFixed(3)}% | ${value.task.candidate.macro_f1.toFixed(6)} | ${value.bytes.toLocaleString("en-US")} | ${m.p50_ms.toFixed(6)} | ${m.p95_ms.toFixed(6)} | ${(ref.isolated_measurement.p50_ms / m.p50_ms).toFixed(2)}× | ${(m.process_peak_rss_bytes / 1048576).toFixed(2)} |\n`;
  }
  linuxDetails += "\n";
}
md = md
  .replace("## macOS ARM:", linuxSection + "## macOS ARM:")
  .replace(
    "## Protocol and reproducibility",
    linuxDetails + "## Protocol and reproducibility",
  );
const comparisons = Object.entries({ linux, macos: v2 }).flatMap(
  ([platform, record]) =>
    record.runs.map((r) => {
      const a = r.results.ort_fp32,
        b = r.results.kerneloom_selected;
      return {
        id: `${platform}-${r.architecture[1]}-${r.seed}`,
        platform,
        model: r.architecture.slice(1, -1).join("→"),
        seed: r.seed,
        recipe: r.selection.selected,
        baseline: {
          bytes: a.bytes,
          latency: a.isolated_measurement.p50_ms,
          accuracy: a.task.candidate.accuracy,
        },
        selected: b
          ? {
              bytes: b.bytes,
              latency: b.isolated_measurement.p50_ms,
              accuracy: b.task.candidate.accuracy,
            }
          : null,
        passed: Boolean(r.test_quality_pass && r.test_resource_pass),
      };
    }),
);
const qualified = comparisons.filter((r) => r.selected && r.passed);
const bestLatency = qualified.reduce((a, b) =>
  a.selected.latency / a.baseline.latency <
  b.selected.latency / b.baseline.latency
    ? a
    : b,
);
const bestSize = Math.max(
  ...qualified.map((r) => 100 * (1 - r.selected.bytes / r.baseline.bytes)),
);
const bestLatencyGain =
  100 * (1 - bestLatency.selected.latency / bestLatency.baseline.latency);
fs.writeFileSync(
  "lib/deployment-data.json",
  JSON.stringify(
    { comparisons, bestLatencyId: bestLatency.id, bestLatencyGain, bestSize },
    null,
    2,
  ) + "\n",
);
const highlights = `
<div class="result-highlights">
<p><strong class="result-best">${bestSize.toFixed(1)}% smaller</strong><br>ONNX files · all three larger Linux models</p>
<p><strong class="result-best">${bestLatencyGain.toFixed(1)}% lower latency</strong><br>Best observed p50 · Linux ${bestLatency.model}, seed ${bestLatency.seed}</p>
<p><strong class="result-best">${unchanged}/${v2.runs.length} unchanged accuracy</strong><br>ARM storage models · ${passed}/${v2.runs.length} latency budgets pass</p>
</div>

Compared with optimized ORT FP32 on the same platform. The three larger Linux models measured 9.5–21.4% lower p50; the highlighted maximum is one observed run, not a universal guarantee. **Red bold highlights measured gains; summary-table highlights require both independent task and resource budgets to pass.** Exact equivalents made with direct recipes can achieve the same results.

`;
md = md.replace("## Linux x86_64:", highlights + "## Linux x86_64:");
// Emphasize summary-row gains only when both independent gates passed.
md = md
  .split("\n")
  .map((line) => {
    if (!line.startsWith("| ") || !line.endsWith("| Pass |")) return line;
    const cells = line.split("|");
    // The summary tables differ: ARM has nine columns, Linux has eight.
    const indices = cells.length === 11 ? [4] : [3, 7];
    for (const i of indices)
      cells[i] = ` <strong class="result-best">${cells[i].trim()}</strong> `;
    return cells.join("|");
  })
  .join("\n");
fs.writeFileSync("../docs/deployment-results.md", md);
