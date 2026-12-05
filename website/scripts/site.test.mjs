import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
const root = path.resolve("out");
const files = fs
  .readdirSync(root, { recursive: true })
  .filter(
    (f) =>
      f.endsWith(".html") && !f.includes("404") && !f.includes("_not-found"),
  );
test("all rendered pages have semantic content, canonical, and unique title", () => {
  const titles = new Set();
  for (const file of files) {
    const html = fs.readFileSync(path.join(root, file), "utf8");
    assert.match(html, /<html lang="en"/);
    assert.match(html, /<main/);
    assert.equal((html.match(/<h1[ >]/g) || []).length, 1, file);
    assert.match(html, /rel="canonical"/);
    const title = html.match(/<title>(.*?)<\/title>/)?.[1];
    assert.ok(title, file);
    assert.ok(!titles.has(title), title);
    titles.add(title);
  }
});
test("every project-local link resolves in static output", () => {
  for (const file of files) {
    const html = fs.readFileSync(path.join(root, file), "utf8");
    for (const [, href] of html.matchAll(/href="(\/kerneloom[^"?#]*)/g)) {
      let target = href.slice("/kerneloom".length) || "/";
      if (target.endsWith("/")) target += "index.html";
      assert.ok(fs.existsSync(path.join(root, target)), `${file} -> ${href}`);
    }
  }
});
test("crawler assets contain source links and no invented ratings", () => {
  for (const file of [
    "sitemap.xml",
    "llms.txt",
    "llms-full.txt",
    "social.png",
    "icon.svg",
  ])
    assert.ok(fs.statSync(path.join(root, file)).size > 0);
  assert.ok(
    fs
      .readFileSync(path.join(root, "llms.txt"), "utf8")
      .includes("Experimental alpha"),
  );
  assert.ok(
    !fs
      .readFileSync(path.join(root, "index.html"), "utf8")
      .includes("aggregateRating"),
  );
});

test("benchmark downloads match original evidence and rendered metrics match each record", () => {
  const html = fs.readFileSync(
    path.join(root, "docs/benchmarks/index.html"),
    "utf8",
  );
  for (const file of ["results.json", "results-linux-x86_64.json"]) {
    const source = fs.readFileSync("../experiments/uci-har/" + file);
    assert.deepEqual(fs.readFileSync(path.join(root, "data", file)), source);
    const record = JSON.parse(source);
    for (const row of Object.values(record.results).filter((r) =>
      Number.isFinite(r.median_p50_ms),
    )) {
      assert.ok(html.includes(row.median_p50_ms.toFixed(6)));
      assert.ok(html.includes(row.median_p95_ms.toFixed(6)));
      assert.ok(html.includes((row.accuracy * 100).toFixed(3) + "%"));
      assert.ok(
        html.includes(
          (record.results.ort_fp32.median_p50_ms / row.median_p50_ms).toFixed(
            2,
          ) + "×",
        ),
      );
    }
    for (const c of record.selection.candidates)
      assert.ok(html.includes(c.fidelity.max_relative_l2.toFixed(6)));
  }
  assert.ok(html.includes("Not in these experiments"));
  assert.ok(html.includes("No optimized candidate selected"));
  assert.ok(html.includes("not a gain over ORT"));
});

test("deployment evidence retains all platforms, baselines and failed budgets", () => {
  const html = fs.readFileSync(
    path.join(root, "docs/deployment-results/index.html"),
    "utf8",
  );
  for (const suffix of ["macos", "linux"]) {
    for (const stage of ["int8", "storage"]) {
      const name = `results-${stage}-${suffix}.json`;
      const source = fs.readFileSync(`../experiments/dsads/${name}`);
      assert.deepEqual(
        fs.readFileSync(path.join(root, "data", "dsads-" + name)),
        source,
      );
      if (stage !== "storage") continue;
      const record = JSON.parse(source);
      assert.equal(record.runs.length, 6);
      for (const run of record.runs) {
        for (const result of Object.values(run.results)) {
          assert.ok(
            html.includes(result.isolated_measurement.p50_ms.toFixed(6)),
          );
          assert.ok(
            html.includes(result.isolated_measurement.p95_ms.toFixed(6)),
          );
          assert.ok(
            html.includes(
              (result.task.candidate.accuracy * 100).toFixed(3) + "%",
            ),
          );
          assert.ok(html.includes(result.bytes.toLocaleString("en-US")));
        }
        const selected = run.results.kerneloom_selected;
        if (selected) {
          const equivalent =
            run.selection.selected === "fp16_storage"
              ? "direct_fp16_storage"
              : "ort_dynamic";
          assert.equal(selected.sha256, run.results[equivalent].sha256);
        }
      }
    }
  }
  assert.ok(html.includes("5.2% regression"));
  assert.ok(html.includes("FAIL"));
  assert.ok(html.includes("No feasible candidate"));
  assert.ok(html.includes("not over an equivalent direct INT8 call"));
  assert.ok(html.includes("not an independent external test"));
});

test("homepage comparisons and best-result claims derive from published evidence", () => {
  const data = JSON.parse(fs.readFileSync("lib/deployment-data.json", "utf8"));
  assert.equal(data.comparisons.length, 12);
  for (const row of data.comparisons) {
    const source = JSON.parse(
      fs.readFileSync(
        `../experiments/dsads/results-storage-${row.platform}.json`,
        "utf8",
      ),
    );
    const run = source.runs.find(
      (r) =>
        r.architecture.slice(1, -1).join("→") === row.model &&
        r.seed === row.seed,
    );
    assert.ok(run);
    assert.equal(row.baseline.bytes, run.results.ort_fp32.bytes);
    assert.equal(
      row.baseline.latency,
      run.results.ort_fp32.isolated_measurement.p50_ms,
    );
    assert.equal(row.selected?.bytes, run.results.kerneloom_selected?.bytes);
    assert.equal(
      row.selected?.latency,
      run.results.kerneloom_selected?.isolated_measurement.p50_ms,
    );
    assert.equal(
      row.selected?.accuracy,
      run.results.kerneloom_selected?.task.candidate.accuracy,
    );
    assert.equal(
      row.passed,
      Boolean(run.test_quality_pass && run.test_resource_pass),
    );
  }
  const pass = data.comparisons.filter((r) => r.selected && r.passed);
  assert.equal(
    data.bestLatencyGain,
    Math.max(
      ...pass.map((r) => 100 * (1 - r.selected.latency / r.baseline.latency)),
    ),
  );
  assert.equal(
    data.bestSize,
    Math.max(
      ...pass.map((r) => 100 * (1 - r.selected.bytes / r.baseline.bytes)),
    ),
  );
  const home = fs.readFileSync(path.join(root, "index.html"), "utf8");
  assert.ok(home.includes(data.bestLatencyGain.toFixed(1) + "%"));
  assert.ok(home.includes("best observed"));
  assert.ok(home.includes("Versus optimized ORT FP32"));
});

test("mixed-precision comparison displays every search outcome and matches recorded values", () => {
  const html = fs.readFileSync(
    path.join(root, "docs/mixed-precision-results/index.html"),
    "utf8",
  );
  for (const name of fs
    .readdirSync("../experiments/mixed-precision")
    .filter((f) => /^results-.*\.json$/.test(f))) {
    const record = JSON.parse(
      fs.readFileSync("../experiments/mixed-precision/" + name, "utf8"),
    );
    assert.equal(record.runs.length, 6);
    for (const row of record.runs) {
      for (const arm of record.protocol.arms) {
        const result = row.arms[arm];
        assert.ok(html.includes(row.model));
        assert.ok(html.includes(arm));
        assert.ok(html.includes(result.search.elapsed_seconds.toFixed(3)));
        if (result.bytes) {
          assert.ok(
            html.includes(
              (100 * (1 - result.bytes / row.reference_bytes)).toFixed(2) + "%",
            ),
          );
          assert.ok(
            html.includes(
              (result.test_timing.p50_ms / row.reference_timing.p50_ms).toFixed(
                3,
              ) + "×",
            ),
          );
        }
      }
    }
  }
  assert.match(html, /no latency gate/);
  assert.match(html, /not a real-data performance result/);
  assert.match(
    fs.readFileSync(path.join(root, "index.html"), "utf8"),
    /illustrative precision plan/,
  );
});

test("structural evidence keeps all 24 cases and derives scoped claims from measurements", () => {
  const data = JSON.parse(fs.readFileSync("lib/sequence-data.json", "utf8"));
  assert.equal(data.records.length, 24);
  const html = fs.readFileSync(
    path.join(root, "docs/sequence-results/index.html"),
    "utf8",
  );
  for (const row of data.records) {
    const source = JSON.parse(
      fs.readFileSync(
        `../experiments/sequence-models/results-${row.record}.json`,
        "utf8",
      ),
    );
    const record = source.runs.find((r) => r.name === row.model);
    assert.equal(
      row.strict_win,
      record.arms.weighted.comparison_vs_tuned_ort.strict_win,
    );
    assert.equal(row.quality_pass, record.arms.weighted.test_quality_pass);
    assert.equal(row.direct_bytes, record.arms.ort_tuned.bytes);
    assert.equal(row.weighted_bytes, record.arms.weighted.bytes);
    assert.equal(row.weighted_p50_ms, record.timing.weighted.p50_ms);
    assert.equal(
      row.reduction,
      record.arms.weighted.comparison_vs_tuned_ort.file_reduction,
    );
    assert.equal(
      row.speedup,
      record.arms.weighted.comparison_vs_tuned_ort.speedup_p50,
    );
    assert.ok(html.includes(row.model));
    assert.ok(html.includes(row.weighted_p50_ms.toFixed(6)));
    assert.ok(html.includes((row.reduction * 100).toFixed(2) + "%"));
  }
  assert.equal(data.wins.length, 1);
  const home = fs.readFileSync(path.join(root, "index.html"), "utf8");
  assert.match(home, /1<!-- -->\/<!-- -->24|1\/24/);
  assert.match(home, /Linux has no strict wins/);
  assert.ok(home.includes((data.wins[0].reduction * 100).toFixed(2)));
  assert.ok(home.includes((100 * (1 - 1 / data.wins[0].speedup)).toFixed(2)));
  assert.match(html, /Separate-process confirmation/);
  assert.match(html, /FAIL/);
});

test("phone layout evidence preserves every control and the negative confirmation", () => {
  const html = fs.readFileSync(path.join(root, "docs/lowlevel-results/index.html"), "utf8");
  const home = fs.readFileSync(path.join(root, "index.html"), "utf8");
  let completedJobs = 0;
  let wins = 0;
  for (const panel of ["har19", "dsads-tcn7"]) {
    const base = `../experiments/mobile/results/lowlevel-cloud/${panel}`;
    const summary = JSON.parse(fs.readFileSync(`${base}/summary.json`, "utf8"));
    const audit = JSON.parse(fs.readFileSync(`${base}/audit.json`, "utf8"));
    const index = JSON.parse(fs.readFileSync(`${base}/index.json`, "utf8"));
    assert.equal(summary.complete, true);
    assert.equal(summary.smoke_only, false);
    assert.equal(summary.emulator, false);
    assert.deepEqual(index.reported_compute_units, ["CPU"]);
    assert.deepEqual(index.job_statuses, { done: 40 });
    completedJobs += index.job_statuses.done;
    assert.equal(summary.rows.length, 5);
    const direct = summary.rows.find(r => r.arm === "fp32");
    const candidate = summary.rows.find(r => r.arm === "rewrite_corridor");
    for (const row of summary.rows) {
      assert.equal(row.status, "ok");
      assert.equal(row.vendor_trace_round_median_ms.length, 5);
      assert.ok(html.includes((100 * row.test.accuracy).toFixed(4) + "%"));
      assert.ok(html.includes((100 * row.test.macro_f1).toFixed(4) + "%"));
    }
    assert.equal(candidate.test.accuracy, direct.test.accuracy);
    assert.equal(candidate.test.macro_f1, direct.test.macro_f1);
    const comparison = audit.comparisons.find(r => r.candidate === candidate.id && r.direct === direct.id);
    wins += Number(comparison.observed_accuracy_preserving_speedup);
    assert.ok(html.includes(Math.abs(100 * comparison.trace_latency_reduction).toFixed(2) + "%"));
  }
  assert.equal(completedJobs, 80);
  assert.equal(wins, 0);
  assert.match(html, /80 successful hardware jobs/);
  assert.match(html, /0\/2 corridor panels/);
  assert.match(html, /reversing the primary aggregate/);
  assert.match(home, /zero full-rule phone wins/);
});

test("layout claims retain both ORT versions, all platforms and the quality controls", () => {
  const html = fs.readFileSync(path.join(root, "docs/lowlevel-results/index.html"), "utf8");
  const home = fs.readFileSync(path.join(root, "index.html"), "utf8");
  for (const [folder, version, expectedWins] of [
    ["lowlevel-native", "1.23.2", 1],
    ["lowlevel-native-ort132", "1.32.0", 2],
  ]) {
    const base = `../experiments/mobile/results/${folder}`;
    const panels = fs.readdirSync(base);
    assert.equal(panels.length, 6);
    let wins = 0;
    for (const name of panels) {
      const summary = JSON.parse(fs.readFileSync(`${base}/${name}/summary.json`, "utf8"));
      const audit = JSON.parse(fs.readFileSync(`${base}/${name}/audit.json`, "utf8"));
      const index = JSON.parse(fs.readFileSync(`${base}/${name}/index.json`, "utf8"));
      assert.equal(index.ort_version, version);
      assert.equal(summary.complete, true);
      assert.equal(summary.rows.length, 5);
      const direct = summary.rows.find(r => r.arm === "fp32");
      const candidate = summary.rows.find(r => r.arm === "rewrite_corridor");
      assert.equal(candidate.test.accuracy, direct.test.accuracy);
      assert.equal(candidate.test.macro_f1, direct.test.macro_f1);
      assert.equal(candidate.round_p50_ms.length, 5);
      const comparison = audit.comparisons.find(r => r.candidate === candidate.id && r.direct === direct.id);
      wins += Number(comparison.observed_accuracy_preserving_speedup);
      const reduction = Math.abs(100 * comparison.trace_latency_reduction).toFixed(2);
      assert.ok(html.includes(reduction + "%"), name + " reduction missing");
      if (version === "1.32.0" && name.startsWith("ubuntu-latest-")) {
        assert.ok(home.includes(reduction + "%"), "homepage claim differs from raw audit");
      }
      const qdq = summary.rows.find(r => r.arm === "direct_static_qdq");
      assert.ok(qdq.test.accuracy < direct.test.accuracy);
    }
    assert.equal(wins, expectedWins);
  }
  assert.match(html, /not a confidence interval/);
  assert.match(html, /not isolate the causal effect/);
  assert.match(html, /Unsupported|unsupported/);
});
