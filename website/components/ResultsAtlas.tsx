"use client";
import { useState } from "react";
import Link from "next/link";
import evidence from "@/lib/deployment-data.json";

export function ResultsAtlas() {
  const [metric, setMetric] = useState<"bytes" | "latency">("bytes");
  return (
    <section
      className="results-atlas"
      id="results"
      aria-labelledby="results-title"
    >
      <div className="section-intro">
        <h2 id="results-title">
          The gains.
          <br />
          The whole picture.
        </h2>
        <div>
          <p>
            Two model sizes. Three training seeds. Two platforms. Explore every
            measured outcome against the same-model ORT FP32 baseline.
          </p>
          <Link className="text-link" href="/docs/deployment-results/">
            Read the complete study ↗
          </Link>
        </div>
      </div>
      <div className="atlas-controls">
        <div
          className="platform-switch"
          role="group"
          aria-label="Result metric"
        >
          <button
            aria-pressed={metric === "bytes"}
            onClick={() => setMetric("bytes")}
          >
            File size
          </button>
          <button
            aria-pressed={metric === "latency"}
            onClick={() => setMetric("latency")}
          >
            Latency
          </button>
        </div>
        <p>
          Relative to FP32 · lower is better{" "}
          <span className="reference-key">Reference = 100%</span>
        </p>
      </div>
      <div className="atlas-plots" aria-live="polite">
        {[
          {
            key: "linux",
            label: "Linux x86_64",
            summary: "5 selected · 5 confirmed",
          },
          {
            key: "macos",
            label: "macOS ARM",
            summary: "6 selected · 5 confirmed",
          },
        ].map((platform) => (
          <div className="atlas-plot" key={platform.key}>
            <div className="atlas-plot-heading">
              <h3>{platform.label}</h3>
              <span>{platform.summary}</span>
            </div>
            <div className="atlas-axis" aria-hidden="true">
              <span>Model / seed</span>
              <div>
                <span>0</span>
                <span>50%</span>
                <span>100%</span>
                <span>125%</span>
              </div>
              <span>Change</span>
            </div>
            {evidence.comparisons
              .filter((r) => r.platform === platform.key)
              .map((run) => {
                const ratio = run.selected
                  ? run.selected[metric] / run.baseline[metric]
                  : null;
                const gain = ratio === null ? null : 100 * (1 - ratio);
                return (
                  <div
                    className={`atlas-row ${run.passed && gain !== null && gain > 0 ? "confirmed" : ""}`}
                    key={run.id}
                    data-run={run.id}
                  >
                    <div className="atlas-model">
                      {run.model}
                      <span>seed {run.seed}</span>
                    </div>
                    <div className="atlas-track" aria-hidden="true">
                      <span className="atlas-baseline" />
                      {ratio !== null && (
                        <span
                          className="atlas-value"
                          style={{ width: `${ratio * 80}%` }}
                        />
                      )}
                    </div>
                    <div className="atlas-delta">
                      {gain === null ? (
                        <span>No selection</span>
                      ) : (
                        <>
                          <strong
                            className={
                              run.passed && gain > 0 ? "result-best" : ""
                            }
                          >
                            {Math.abs(gain).toFixed(1)}%{" "}
                            {metric === "bytes"
                              ? "smaller"
                              : gain >= 0
                                ? "lower"
                                : "higher"}
                          </strong>
                          {!run.passed && <span>Budget missed</span>}
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
          </div>
        ))}
      </div>
      <div className="study-takeaways">
        <p>
          <strong className="result-best">
            {evidence.bestSize.toFixed(1)}%
          </strong>
          <span>
            smaller files
            <br />
            All three larger Linux models
          </span>
        </p>
        <p>
          <strong className="result-best">
            {evidence.bestLatencyGain.toFixed(1)}%
          </strong>
          <span>
            lower p50 · best observed
            <br />
            Linux 512→256, seed 19
          </span>
        </p>
        <p>
          <strong>6/6</strong>
          <span>
            unchanged test accuracy
            <br />
            ARM storage models · 5/6 budgets pass
          </span>
        </p>
      </div>
      <p className="study-note">
        Versus optimized ORT FP32. Larger Linux models measured 9.5–21.4% lower
        p50. Red marks budget-confirmed reductions. Timing is local; equivalent
        direct recipes can produce the same graphs. ARM has one 5.2%
        latency-budget miss; one Linux model has no feasible candidate.
      </p>
    </section>
  );
}
