import Link from "next/link";
import { StructuralEvidence } from "@/components/StructuralEvidence";
import { PrecisionSearch } from "@/components/PrecisionSearch";
import { MeasuredComparison } from "@/components/MeasuredComparison";
import { ResultsAtlas } from "@/components/ResultsAtlas";
import { Weave } from "@/components/Weave";
import { NeuralNetwork } from "@/components/NeuralNetwork";
import { Copy } from "@/components/Copy";
import { repo, site, description } from "@/lib/site";
const commands =
  "git clone https://github.com/lab-ambient/kerneloom.git\ncd kerneloom\nuv sync --locked\nuv run kerneloom doctor\nuv run kerneloom demo --run --out artifacts/first-run";
export default function Home() {
  return (
    <main id="main">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify({
            "@context": "https://schema.org",
            "@type": "SoftwareSourceCode",
            name: "Kerneloom",
            description,
            codeRepository: repo,
            url: site + "/",
            programmingLanguage: "Python",
            license: repo + "/blob/main/LICENSE",
            author: {
              "@type": "Organization",
              name: "Lab Ambient",
              url: "https://github.com/lab-ambient",
            },
            runtimePlatform: "ONNX Runtime CPU",
            version: "0.1.0a1",
          }),
        }}
      />
      <section className="hero">
        <div className="hero-copy">
          <h1>
            Compare the options.
            <br />
            <span>Keep the evidence.</span>
          </h1>
          <p>
            Compare optimizations for your ONNX sensor model against quality,
            size and latency budgets. Inspect every candidate and export a
            selected graph only when it qualifies.
          </p>
          <div className="actions">
            <Link className="button" href="/docs/getting-started/">
              Run your first experiment <span aria-hidden="true">↗</span>
            </Link>
            <a className="text-link" href={repo}>
              Explore the source
            </a>
          </div>
          <p className="status">
            <span />
            Open source · Experimental alpha
          </p>
        </div>
        <div className="hero-visuals">
          <Weave />
        </div>
      </section>
      <div className="definition">
        <p>
          <strong>
            Kerneloom is an ONNX optimization toolkit for sensor models.
          </strong>{" "}
          It rewrites eligible operators into low-rank factors, compares INT8,
          joint precision plans and storage candidates using ONNX Runtime,
          checks them against explicit constraints, and reports what passed,
          failed, or changed.
        </p>
        <span>By Lab Ambient</span>
      </div>
      <section className="comparison-section" id="model-comparison">
        <div className="comparison-story">
          <h2>
            One model.
            <br />
            Measured tradeoffs.
          </h2>
          <p>
            A smaller file is one part of the decision. Inspect latency, test
            accuracy and the deployment budget together.
          </p>
          <p className="detail-note">
            Choose a platform and model to see its measured result. File sizes
            are serialized ONNX bytes; timing excludes loading and
            preprocessing.
          </p>
          <Link className="text-link" href="/docs/benchmark-methodology/">
            How we measure ↗
          </Link>
        </div>
        <MeasuredComparison />
      </section>
      <section className="workflow" id="workflow">
        <div className="section-intro">
          <h2>
            A clear path
            <br />
            to deployment.
          </h2>
          <div>
            <p>
              Bring a supported trained model and representative data. Set your
              constraints. Get a report, plus a selected graph if one qualifies.
            </p>
            <Link className="text-link" href="/docs/architecture/">
              Inside the workflow ↗
            </Link>
          </div>
        </div>
        <NeuralNetwork />
        <ol className="pipeline">
          <li>
            <h3>Bring your model</h3>
            <div className="pipeline-artifact">
              <span>ONNX</span>
              <code>encoder.onnx</code>
              <span className="tensor-lines" aria-hidden="true">
                <i />
                <i />
                <i />
                <i />
                <i />
              </span>
            </div>
            <p>
              Fixed-shape graph with separate calibration, validation and test
              data.
            </p>
          </li>
          <li>
            <h3>Compare the candidates</h3>
            <div className="recipe-paths">
              <span>Dynamic INT8</span>
              <span>Static QDQ</span>
              <span>Low-rank factors</span>
              <span>FP16 weight storage</span>
            </div>
            <p>
              Measure quality, file size and latency against explicit acceptance
              budgets.
            </p>
          </li>
          <li>
            <h3>Take the evidence with you</h3>
            <div className="pipeline-files">
              <code>selected.onnx</code>
              <code>report.json</code>
              <code>report.html</code>
            </div>
            <p>
              Evaluate independently. If nothing qualifies, retain the FP32
              reference.
            </p>
          </li>
        </ol>
      </section>
      <div className="definition"><p><strong>One configuration, separate selection and testing.</strong>{" "}Preflight all three splits before building candidates, then evaluate the frozen selection on held-out data. Four real HAR/DSADS models matched the manual API workflow exactly. External developer time savings remain unmeasured.{" "}<Link href="/docs/workflow/">Workflow, results and limits ↗</Link></p></div>
      <div className="definition">
        <p><strong>Change budgets without rebuilding every candidate.</strong>{" "}
          On four trained HAR/DSADS classifiers, all 12 budget decisions matched a fresh fixed-recipe search.
          Initial searches plus reselects used 24 rather than 72 builds and 2.934 rather than 8.517 seconds.
          Timings are reused, not remeasured; this improves the experiment workflow, not inference speed.{" "}
          <a href="/kerneloom/docs/budget-reuse/">Core change, controls and full results ↗</a></p>
      </div>
      <div className="definition">
        <p><strong>Decision audit: 15 cases, all outcomes retained.</strong>{" "}
          Five synthetic graph families under three policies produced five selections and ten refusals.
          Every decision matched the independent constraint oracle; all five selected graphs passed held-out fidelity checks.
          This tests the selection workflow, not sensor accuracy or an advantage over a configured competing tool.
          {" "}<Link href="/docs/positioning-experiment/">Read the protocol and complete results ↗</Link>
        </p><span>Synthetic engineering experiment</span>
      </div>
      <div className="definition"><p><strong>Per-layer compression, measured against tuned ORT.</strong>{" "}An exploratory INT8 follow-up passed held-out checks on 7 of 8 trained models. In the six jointly passing cases, files were 10–50% smaller than the matched tuned-ORT arm. One random-allocation control was smaller; one selected model failed. The first FP32 allocation experiment had no adaptive selection. This is reused benchmark evidence. A prospectively frozen MHEALTH study narrows the result: only one of four models gains size at passing quality (31.26%); two tie direct ORT controls and one fails in every arm. On the Galaxy S24 family CPU cloud panel, 0/4 met the combined quality, size and latency criteria. The smaller passing CNN was slower in four of five rounds.{" "}<Link href="/docs/layer-allocation/">All controls, failures and usage ↗</Link></p></div>
      <StructuralEvidence />
      <ResultsAtlas />
      <PrecisionSearch />
      <section className="models">
        <div>
          <h2>
            Know your
            <br />
            model’s path.
          </h2>
          <p>
            Twelve trained sequence checkpoints complement five synthetic graph
            families. Compatibility follows the exported operators and bindings.
          </p>
          <Link className="text-link" href="/docs/models/">
            Explore model coverage ↗
          </Link>
        </div>
        <div className="coverage-matrix">
          <div className="coverage-head">
            <span>Graph family</span>
            <span>Recipe target</span>
          </div>
          <dl>
            {[
              ["MLP", "MatMul projections"],
              ["1D CNN", "Convolution + projection"],
              ["Residual TCN", "Temporal convolution + projection"],
              ["LSTM", "Projection head · recurrence stays FP32"],
              ["Attention", "Eligible MatMul nodes"],
            ].map(([name, coverage]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{coverage}</dd>
              </div>
            ))}
          </dl>
          <p className="small">
            Fixtures are untrained. Pretrained checkpoints are not certified.
          </p>
        </div>
      </section>
      <section className="quickstart" id="start">
        <div>
          <h2>
            Start with one
            <br />
            complete experiment.
          </h2>
          <p>
            No account. No GPU. No checkpoint download. The built-in demo takes
            you from an untrained fixture to a report and held-out evaluation.
          </p>
          <Link className="text-link" href="/docs/getting-started/">
            Installation and prerequisites ↗
          </Link>
        </div>
        <div className="terminal">
          <div>
            <span>Python 3.12+ · uv</span>
            <Copy text={commands} />
          </div>
          <pre tabIndex={0} aria-label="Quick start commands">
            <code>{commands}</code>
          </pre>
          <p>Open artifacts/first-run/run/report.html</p>
        </div>
      </section>
      <section className="questions">
        <h2>
          A few useful
          <br />
          distinctions.
        </h2>
        <div className="question-list">
          <details>
            <summary>When is direct ONNX Runtime enough?</summary>
            <p>If you already know the recipe and have an evaluation harness, direct ORT may be simpler. Kerneloom is useful when its supported candidate search, quality gates and retained failure reports fit your experiment. External user time savings have not yet been measured.</p>
          </details>

          <details>
            <summary>Is Kerneloom a new inference engine?</summary>
            <p>
              No. Kerneloom rewrites eligible graphs and measures optimization
              candidates using ONNX Runtime. Ambit is the separate deployment
              runtime.{" "}
              <Link href="/docs/comparison/">
                Compare the responsibilities.
              </Link>
            </p>
          </details>
          <details>
            <summary>Do I need to train a new sensor model?</summary>
            <p>
              No. Bring an existing model exported to supported ONNX. The
              included random fixtures test the workflow; they do not understand
              sensor activity.
            </p>
          </details>
          <details>
            <summary>What happens if no candidate passes?</summary>
            <p>
              You get a no_feasible_candidate report. Kerneloom keeps the
              original reference and does not silently relax your thresholds.
            </p>
          </details>
          <details>
            <summary>Can I use it without Ambit?</summary>
            <p>
              Yes. Optimization and evaluation are standalone. Exporting to
              Ambit is optional and has its own graph contract.
            </p>
          </details>
        </div>
      </section>
    </main>
  );
}
