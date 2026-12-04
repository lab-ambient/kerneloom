"use client";
import { useState } from "react";
import Link from "next/link";
import evidence from "@/lib/deployment-data.json";

function ComparisonBars({
  title,
  baseline,
  selected,
  format,
}: {
  title: string;
  baseline: number;
  selected: number | null;
  format: (value: number) => string;
}) {
  const max = Math.max(baseline, selected ?? 0);
  return (
    <div className="comparison-chart">
      <h3>
        {title} <span>Lower is better</span>
      </h3>
      {[
        { name: "ORT FP32", value: baseline, selected: false },
        { name: "Kerneloom", value: selected, selected: true },
      ].map((row) => (
        <div
          className={`comparison-row ${row.selected ? "is-selected" : ""}`}
          key={row.name}
        >
          <div>
            <span>{row.name}</span>
            <strong>
              {row.value === null ? "Not selected" : format(row.value)}
            </strong>
          </div>
          <div className="comparison-track" aria-hidden="true">
            <span
              style={{
                width: `${row.value === null ? 0 : (100 * row.value) / max}%`,
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
export function MeasuredComparison() {
  const [id, setId] = useState(evidence.bestLatencyId);
  const run = evidence.comparisons.find((r) => r.id === id)!;
  const rows = evidence.comparisons.filter((r) => r.platform === run.platform);
  const selected = run.selected;
  const reduction = selected
    ? 100 * (1 - selected.bytes / run.baseline.bytes)
    : 0;
  const latencyGain = selected
    ? 100 * (1 - selected.latency / run.baseline.latency)
    : 0;
  return (
    <section
      className={`measured-comparison ${run.passed ? "" : "not-confirmed"}`}
      aria-labelledby="comparison-title"
    >
      <div className="comparison-heading">
        <h2 id="comparison-title">Explore one result.</h2>
        <div
          className="platform-switch"
          role="group"
          aria-label="Benchmark platform"
        >
          {[
            { key: "linux", name: "Linux" },
            { key: "macos", name: "ARM" },
          ].map((p) => (
            <button
              key={p.key}
              aria-pressed={run.platform === p.key}
              onClick={() =>
                setId(`${p.key}-${run.model.split("→")[0]}-${run.seed}`)
              }
            >
              {p.name}
            </button>
          ))}
        </div>
      </div>
      <div className="comparison-selection">
        <label htmlFor="comparison-model">Model / seed</label>
        <select
          id="comparison-model"
          value={id}
          onChange={(e) => setId(e.target.value)}
        >
          {rows.map((r) => (
            <option key={r.id} value={r.id}>
              {r.model} · seed {r.seed}
              {r.id === evidence.bestLatencyId ? " · best latency gain" : ""}
            </option>
          ))}
        </select>
      </div>
      <div aria-live="polite" aria-atomic="true">
        <div className="comparison-charts">
          <ComparisonBars
            title="Model file"
            baseline={run.baseline.bytes}
            selected={selected?.bytes ?? null}
            format={(n) => (n / 1000).toFixed(1) + " kB"}
          />
          <ComparisonBars
            title="Inference p50"
            baseline={run.baseline.latency}
            selected={selected?.latency ?? null}
            format={(n) => (n * 1000).toFixed(3) + " µs"}
          />
        </div>
        {selected ? (
          <>
            <p className="comparison-result">
              <strong className={run.passed ? "result-best" : ""}>
                {reduction.toFixed(1)}% smaller
              </strong>
              <span> · </span>
              <strong
                className={run.passed && latencyGain > 0 ? "result-best" : ""}
              >
                {Math.abs(latencyGain).toFixed(1)}%{" "}
                {latencyGain >= 0 ? "lower" : "higher"} latency
              </strong>
            </p>
            <p className="comparison-quality">
              Accuracy {(100 * run.baseline.accuracy).toFixed(3)}% →{" "}
              {(100 * selected.accuracy).toFixed(3)}% ·{" "}
              {run.recipe === "dynamic_int8"
                ? "Dynamic INT8"
                : "FP16 storage / FP32 compute"}
            </p>
            <p className="comparison-budget">
              {run.passed
                ? "Independent quality + resource budgets passed."
                : "Budget missed: latency regression exceeds 5%."}
            </p>
          </>
        ) : (
          <p className="comparison-budget no-selection">
            No feasible candidate. Validation rejected the available recipes;
            the FP32 reference is retained.
          </p>
        )}
      </div>
      <p className="comparison-footnote">
        {run.platform === "linux"
          ? "Linux x86_64 · 5/6 selected, all five confirmed."
          : "macOS ARM · 6/6 selected, 5/6 budgets confirmed."}{" "}
        <Link href="/docs/deployment-results/">
          All results and direct baselines
        </Link>
      </p>
    </section>
  );
}
