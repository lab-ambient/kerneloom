import Link from "next/link";
import evidence from "@/lib/sequence-data.json";

export function StructuralEvidence() {
  const example = evidence.wins.find(
    (row) => row.record === "macos-har" && row.model === "cnn-seed-19",
  );
  if (!example) return null;
  const latencyReduction = 100 * (1 - 1 / example.speedup);
  return (
    <section className="structural-study" aria-labelledby="structural-title">
      <div className="section-intro">
        <h2 id="structural-title">
          Change the structure.
          <br />
          Measure the difference.
        </h2>
        <div>
          <p>
            Use calibration activations to replace eligible weight operators
            with smaller low-rank factors. Then compare against tuned direct ORT
            and ordinary SVD.
          </p>
          <Link className="text-link" href="/docs/structural-compression/">
            Run structural compression ↗
          </Link>
        </div>
      </div>
      <div className="structural-result">
        <div className="structural-scope">
          <p className="eyebrow">A scoped positive result</p>
          <h3>
            HAR CNN
            <br />
            macOS ARM · seed 19
          </h3>
          <p>
            Both deployments pass clean and all three stress quality gates. Test
            accuracy: {(example.direct_accuracy * 100).toFixed(2)}% direct ORT →{" "}
            {(example.weighted_accuracy * 100).toFixed(2)}% structural.
          </p>
          <p>
            Ordinary SVD selects the direct recipe here. The activation-weighted
            transform changes the outcome.
          </p>
        </div>
        <div className="structural-metrics">
          {[
            {
              label: "ONNX file size",
              gain: (example.reduction * 100).toFixed(2),
              unit: "smaller",
              direct: example.direct_bytes.toLocaleString("en-US") + " B",
              optimized: example.weighted_bytes.toLocaleString("en-US") + " B",
              ratio: 1 - example.reduction,
            },
            {
              label: "Independent p50",
              gain: latencyReduction.toFixed(2),
              unit: "lower latency",
              direct: example.direct_p50_ms.toFixed(6) + " ms",
              optimized: example.weighted_p50_ms.toFixed(6) + " ms",
              ratio: 1 / example.speedup,
            },
          ].map((metric) => (
            <div className="structural-metric" key={metric.label}>
              <div className="structural-metric-title">
                <h3>{metric.label}</h3>
                <p>
                  <strong>{metric.gain}%</strong> {metric.unit}
                </p>
              </div>
              <dl>
                <div>
                  <dt>Tuned direct ORT</dt>
                  <dd>{metric.direct}</dd>
                </div>
                <div className="structural-bar" aria-hidden="true">
                  <i />
                </div>
                <div>
                  <dt>Weighted + INT8</dt>
                  <dd>{metric.optimized}</dd>
                </div>
                <div className="structural-bar optimized" aria-hidden="true">
                  <i style={{ width: `${metric.ratio * 100}%` }} />
                </div>
              </dl>
            </div>
          ))}
        </div>
      </div>
      <div className="structural-boundary">
        <p>
          <strong>Separate study: backend-aware layout rewrites.</strong> Independent ORT
          1.32.0 confirmation on EPYC 9V74 measured 18.22% lower CNN latency and
          12.06% lower TCN latency versus direct FP32, with unchanged full-test
          accuracy and macro F1. Two of six model/platform panels pass the full
          rule; neither ARM host platform establishes a win. Static QDQ is faster
          in those host panels with lower test quality. The separate 80-job
          Snapdragon layout study has zero full-rule phone wins: timing ranges
          overlap, and the supplementary workload does not confirm acceleration.
        </p>
        <Link className="text-link" href="/docs/lowlevel-results/">
          Layout, kernel and runtime study: all platforms ↗
        </Link>
        <p>
          <strong>
            {evidence.wins.length}/{evidence.model_platform_cases}{" "}
            model/platform cases meet the strict win criterion.
          </strong>{" "}
          Twelve trained CNN/TCN/attention models on two datasets and two
          platforms. Linux has no strict wins in that low-rank experiment. These are small experimental
          classifiers; no general advantage is established.
        </p>
        <p>
          Five interleaved timing rounds; one ORT thread; no loading or
          preprocessing. The positive case also passes a separate-process timing
          confirmation. All failures, fallbacks and search costs remain
          published.
        </p>
        <Link className="text-link" href="/docs/sequence-results/">
          Inspect all {evidence.model_platform_cases} outcomes ↗
        </Link>
        <p>
          The completed Snapdragon CPU study covers 144 cloud jobs and 18 graphs.
          Three new temporal candidates did not pass the combined zero-quality-loss
          and separated-timing gate. Direct static QDQ was fastest in those four panels.
        </p>
        <p>
          <Link className="text-link" href="/docs/qualcomm-results/">
            Snapdragon CPU: full task quality and repeated timings ↗
          </Link>
        </p>
      </div>
    </section>
  );
}
