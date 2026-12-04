import Link from "next/link";

export function PrecisionSearch() {
  return (
    <section className="precision-search" aria-labelledby="precision-title">
      <div className="section-intro">
        <h2 id="precision-title">
          Precision where
          <br />
          it matters.
        </h2>
        <div>
          <p>
            Keep sensitive nodes in FP32. Explore joint INT8 assignments under a
            fixed search budget, then test every declared input condition.
          </p>
          <Link className="text-link" href="/docs/mixed-precision/">
            Run a mixed-precision experiment ↗
          </Link>
        </div>
      </div>
      <div className="precision-body">
        <div className="precision-plan">
          <p className="precision-caption">An illustrative precision plan</p>
          <div
            className="precision-nodes"
            role="img"
            aria-label="Four example nodes: INT8, FP32, INT8, FP32. Sensitive nodes retain higher precision."
          >
            {["INT8", "FP32", "INT8", "FP32"].map((precision, i) => (
              <div
                className={
                  precision === "FP32"
                    ? "precision-node retained"
                    : "precision-node"
                }
                key={i}
              >
                <span>0{i + 1}</span>
                <strong>{precision}</strong>
                <small>{precision === "FP32" ? "Retain" : "Quantize"}</small>
              </div>
            ))}
          </div>
          <p>
            Actual assignments come from your graph and measurements. This
            diagram is not a benchmark result.
          </p>
        </div>
        <div className="precision-contract">
          <h3>A decision you can inspect.</h3>
          <dl>
            <div>
              <dt>Search</dt>
              <dd>Greedy, beam or seeded random. Every probe counts.</dd>
            </div>
            <div>
              <dt>Stress</dt>
              <dd>Explicit noise, bias, gain and missing-input conditions.</dd>
            </div>
            <div>
              <dt>Verify</dt>
              <dd>Reuse the saved policy on independent data.</dd>
            </div>
          </dl>
        </div>
      </div>
      <div className="precision-evidence">
        <p>
          <strong>Implementation, with evidence.</strong> The six-model DSADS
          study did not establish a search advantage over direct dynamic INT8.
          Explore all arms, search costs and held-out outcomes before choosing a
          strategy.
        </p>
        <Link className="text-link" href="/docs/mixed-precision-results/">
          Read the comparison ↗
        </Link>
      </div>
    </section>
  );
}
