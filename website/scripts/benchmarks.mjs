import fs from "node:fs";
import crypto from "node:crypto";
const repo = "https://github.com/lab-ambient/kerneloom";
const names = {
  sklearn_fp32: "scikit-learn FP32",
  ort_fp32: "ORT FP32",
  ort_dynamic_int8: "Direct ORT dynamic INT8",
  ort_static_random_int8: "Direct ORT static INT8",
  kerneloom_selected: "Kerneloom selected (ORT)",
};
const definitions = [
  ["macos-arm64", "macOS ARM64", "results.json"],
  ["linux-x86_64", "Ubuntu x86_64", "results-linux-x86_64.json"],
];
fs.mkdirSync("public/data", { recursive: true });
let md = `# Benchmark results: speed, size and accuracy

See also the [DSADS deployment study: file-size and CPU latency results across six models on two platforms](deployment-results.md). This page reports the UCI HAR classifier benchmarks.

**Does Kerneloom beat direct ONNX Runtime on speed? Not in these experiments.** Both runs compare scikit-learn, optimized ORT FP32, direct ORT INT8 and Kerneloom's selection on 2,947 held-out UCI HAR examples. Kerneloom uses ORT's quantizers and execution backend.

The observed advantage over scikit-learn comes from executing an exported model with ORT. It is **not evidence of a faster Kerneloom quantization algorithm**. The tables below show both baselines so the comparison is explicit.

Recorded December 3, 2026 · 2,947 test examples · trained 561 → 64 → 32 → 6 MLP · one CPU thread.

## Results at a glance

| Finding | macOS ARM64 | Ubuntu x86_64 |
|---|---|---|
| ORT FP32 p50 | 0.004333 ms | 0.006650 ms |
| Selected candidate p50 | No selection | 0.009184 ms |
| Kerneloom decision | No candidate passes; retain reference | Select static INT8 with first linear layer excluded |
| Faster than direct ORT FP32? | No optimized candidate selected | No; selected model takes 38.1% longer |
| Smaller selected model? | No selection | 3.0% smaller |
| Best measured latency among tested paths | ORT FP32 | ORT FP32 |

**How to read speedup:** baseline p50 ÷ row p50. Above 1× means faster; below 1× means slower. Times are milliseconds; lower is better. Size reduction compares serialized ONNX graph bytes with ORT FP32, not RAM. All comparison rows remain visible whether or not they pass selection.

`;
for (const [slug, title, file] of definitions) {
  const raw = fs.readFileSync("../experiments/uci-har/" + file);
  const p = JSON.parse(raw);
  const sha = crypto.createHash("sha256").update(raw).digest("hex");
  fs.writeFileSync("public/data/" + file, raw);
  const ref = p.results.ort_fp32,
    sk = p.results.sklearn_fp32;
  md += `## ${title}: measured results\n\n`;
  md += `| Execution path | Test accuracy | Macro F1 | ONNX bytes | p50 ms | p95 ms | Speedup vs sklearn | Speedup vs ORT FP32 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n`;
  const rows = Object.entries(p.results).filter(([, r]) =>
    Number.isFinite(r.median_p50_ms),
  );
  for (const [key, r] of rows)
    md += `| ${names[key]} | ${(100 * r.accuracy).toFixed(3)}% | ${r.macro_f1.toFixed(6)} | ${r.model_bytes?.toLocaleString("en-US") ?? "n/a"} | ${r.median_p50_ms.toFixed(6)} | ${r.median_p95_ms.toFixed(6)} | ${(sk.median_p50_ms / r.median_p50_ms).toFixed(2)}× | ${(ref.median_p50_ms / r.median_p50_ms).toFixed(2)}× |\n`;
  if (!p.selection.selected)
    md +=
      "\nKerneloom returns **no_feasible_candidate** on this run. The retained FP32 reference is the measured ORT FP32 row; it is not relabeled as a new Kerneloom speedup.\n";
  else
    md += `\nSelected recipe: **${p.selection.selected}**, optimizing **${p.selection.objective}**. It is ${(100 * (1 - p.results.kerneloom_selected.model_bytes / ref.model_bytes)).toFixed(2)}% smaller, but ${(100 * (p.results.kerneloom_selected.median_p50_ms / ref.median_p50_ms - 1)).toFixed(1)}% slower than ORT FP32. Its ${(sk.median_p50_ms / p.results.kerneloom_selected.median_p50_ms).toFixed(2)}× ratio against scikit-learn is a backend/API comparison, not a gain over ORT.\n`;
  const w = 900,
    h = 100 + rows.length * 58;
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><title>${title} measured p50 latency, lower is better</title><rect width="900" height="${h}" fill="#f8f8f5"/><g font-family="sans-serif" font-size="16" fill="#222a30"><text x="16" y="26">${title} · p50 latency in microseconds (lower is better)</text>`;
  for (let n = 0; n <= 50; n += 10) {
    let x = 290 + n * 10;
    svg += `<path d="M${x} 55V${h - 35}" stroke="#d6d8c9"/><text x="${x}" y="${h - 10}" text-anchor="middle">${n}</text>`;
  }
  rows.forEach(([key, r], i) => {
    const y = 65 + i * 58;
    svg += `<text x="16" y="${y + 21}">${names[key]}</text><rect x="290" y="${y}" width="${r.median_p50_ms * 1000 * 10}" height="30" fill="${key === "kerneloom_selected" ? "#a3483d" : key === "ort_fp32" ? "#43596b" : "#71808b"}"/><text x="${300 + r.median_p50_ms * 1000 * 10}" y="${y + 21}">${(r.median_p50_ms * 1000).toFixed(3)} µs</text>`;
  });
  svg += "</g></svg>";
  fs.writeFileSync(`public/data/${slug}-latency.svg`, svg);
  md += `\n<div class="benchmark-chart" tabindex="0" role="region" aria-label="${title} latency chart"><img src="/kerneloom/data/${slug}-latency.svg" alt="${title} p50 latency. ORT FP32 is the fastest measured path. Exact values appear in the preceding table." width="900" height="${h}" /></div>\n\n`;
  md += `### ${title}: every candidate decision\n\nDefault limits: worst validation relative L2 ≤ ${p.selection.max_relative_l2}; minimum cosine ≥ ${p.selection.min_cosine}; exact discrete outputs. These limits were declared before the held-out test.\n\n| Candidate | Bytes | Worst relative L2 | Minimum cosine | Quality gate | Selection |\n|---|---:|---:|---:|---|---|\n`;
  for (const c of p.selection.candidates)
    md += `| ${c.name} | ${c.size_bytes?.toLocaleString("en-US") ?? "n/a"} | ${c.fidelity?.max_relative_l2.toFixed(6) ?? "n/a"} | ${c.fidelity?.min_cosine.toFixed(6) ?? "n/a"} | ${c.quality_pass ? "Pass" : "Fail"} | ${c.name === p.selection.selected ? "Selected" : "Not selected"} |\n`;
  md += `\n**Environment:** ${p.environment.platform}; Python ${p.environment.python}; ONNX Runtime ${p.environment.onnxruntime}; NumPy ${p.environment.numpy}; scikit-learn ${p.environment.sklearn}. CPU model was not captured in the original record, so no processor-specific performance claim is made.\n\n[Download ${title} raw JSON](/kerneloom/data/${file}) · [Source record](${repo}/blob/main/experiments/uci-har/${file})\n\nSHA-256: <code>${sha}</code>. JSON includes five timing rounds, confusion matrices, per-class metrics, model hashes, subject splits, environment and all candidate decisions.\n\n`;
}
md += `## What we can and cannot claim

- **Measured:** on this workload, ORT FP32 has 4.89× / 5.70× p50 speedup ratios than the scikit-learn API on macOS / Linux respectively. The source and converted FP32 predictions were checked for agreement. This measures the backend/API path, not a Kerneloom algorithm.
- **Measured:** directly quantized graphs are roughly 72–73% smaller, but slower than ORT FP32 here. They do not automatically satisfy the numerical quality gate.
- **Kerneloom's demonstrated capability:** reproducible candidate generation, explicit acceptance constraints, held-out task evaluation, and recorded reasons for rejection. Matched direct-ORT and Kerneloom recipes produced identical graph hashes in the macOS run.
- **Not demonstrated:** superiority over OpenVINO, TensorRT, TFLite or ExecuTorch; those systems were not benchmarked. No general device speedup, memory/energy saving, foundation-model quality or statistically significant accuracy gain is claimed.

## Reproduce these experiments

From a fresh checkout with Python 3.12 and uv:

~~~sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked
uv run --with-requirements experiments/uci-har/requirements.txt \\
  python experiments/uci-har/run.py --out artifacts/uci-har-run
~~~

The first run downloads about 58 MB from UCI and verifies a pinned checksum. It trains the reference, exports ONNX, builds candidates and writes results.json. Use a fresh output directory. No GPU or paid compute is required.

Training / calibration / validation / official test contain 5,066 / 1,177 / 1,109 / 2,947 examples, with mutually exclusive subjects. The model uses 40 fixed training epochs and records a convergence warning; it is a modest baseline, not a fully tuned activity classifier. Seed 42 is fixed but training is not bitwise reproducible across platforms.

Timing: single CPU thread, batch 1, 100 warmup calls then 1,000 measured calls per round, five rounds with seeded shuffled backend order. Tables report the median of the five p50/p95 values. Loading and extraction of the 561 features are excluded. All ORT models receive standard runtime graph optimizations. These microsecond API timings share a process; CPU frequency and competing load are uncontrolled. There are no confidence intervals, and one seed does not establish statistical significance.

[Experiment source and full protocol](${repo}/tree/main/experiments/uci-har) · [Successful Ubuntu reproduction](https://github.com/lab-ambient/kerneloom/actions/runs/47236541567) · [Metric definitions and methodology](benchmark-methodology.md)

Data: [UCI HAR, DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K), CC BY 4.0. Dataset credit: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013).

This page, tables and charts are generated directly from the two committed JSON records during the website build. The records are preserved; a website build does not rerun or improve an experiment.
`;
fs.writeFileSync("../docs/benchmarks.md", md);
