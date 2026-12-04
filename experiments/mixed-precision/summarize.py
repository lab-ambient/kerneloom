"""Publish compact tables plus losslessly compressed complete experiment records."""

import argparse
import gzip
import shutil
from pathlib import Path

import numpy as np

from kerneloom.contracts import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parent


def metrics(value):
    result = {"fidelity": {k: v for k, v in value["fidelity"].items() if k != "by_condition"}}
    if "task" in value:
        task = value["task"]
        result["task"] = {
            side: {key: task[side][key] for key in ("accuracy", "macro_f1")}
            for side in ("reference", "candidate")
        }
        a, b = (np.asarray(task[side]["confusion_matrix"]) for side in ("reference", "candidate"))
        support = a.sum(axis=1)
        result["task"]["max_class_recall_drop"] = (
            float(((a.diagonal() - b.diagonal()) / support).max()) if np.all(support) else None
        )
    if "robustness" in value:
        result["robustness"] = {
            "suite_sha256": value["robustness"]["suite_sha256"],
            "scenarios": [
                dict(name=c["name"], **metrics(c)) for c in value["robustness"]["scenarios"]
            ],
        }
    return result


def publish(source, platform_name, source_directory=None):
    raw = read_json(source)
    target = ROOT / f"raw-{platform_name}.json.gz"
    with (
        open(source, "rb") as incoming,
        open(target, "wb") as outgoing,
        gzip.GzipFile(filename="", mode="wb", fileobj=outgoing, mtime=0) as compressed,
    ):
        shutil.copyfileobj(incoming, compressed)
    summary = {k: v for k, v in raw.items() if k != "runs"}
    summary["raw_record"] = {
        "file": target.name,
        "sha256": sha256(target),
        "uncompressed_sha256": sha256(source),
    }
    if source_directory:
        summary["source_files"] = {
            name: sha256(source_directory / name)
            for split in ("calibration", "validation", "test")
            for name in (f"{split}.json", f"{split}.npz", f"{split}-labels.json")
        }
    summary["runs"] = []
    for row in raw["runs"]:
        compact = {k: v for k, v in row.items() if k not in ("arms", "direct", "reference_test")}
        compact["reference_test"] = metrics(row["reference_test"])
        compact["arms"] = {}
        compact["direct"] = {}
        for arm, value in row["arms"].items():
            entry = {k: v for k, v in value.items() if k not in ("candidates", "test")}
            entry["candidates"] = []
            for candidate in value["candidates"]:
                c = {
                    k: v
                    for k, v in candidate.items()
                    if k not in ("fidelity", "task", "robustness", "calibration_ids")
                }
                if "fidelity" in candidate:
                    c.update(metrics(candidate))
                c["calibration_count"] = len(candidate["calibration_ids"])
                entry["candidates"].append(c)
            if "test" in value:
                entry["test"] = metrics(value["test"])
            compact["arms"][arm] = entry
        for name, value in row["direct"].items():
            compact["direct"][name] = {k: v for k, v in value.items() if k != "test"}
            if "test" in value:
                compact["direct"][name]["test"] = metrics(value["test"])
        summary["runs"].append(compact)
    write_json(ROOT / f"results-{platform_name}.json", summary)
    return summary


def render():
    records = [
        (p.stem.removeprefix("results-"), read_json(p)) for p in sorted(ROOT.glob("results-*.json"))
    ]
    lines = [
        "# Mixed-precision search comparison",
        "",
        "**The six DSADS MLPs did not establish an advantage for joint search over direct dynamic INT8.**",
        "All search arms and failed outcomes are included below. This study measures the new capability;",
        "implementing mixed precision is not itself proof of a better optimization algorithm.",
        "",
        "Protocol: six previously trained models, five search arms per platform, at most eight candidates",
        "per arm. All probes and failed builds count. Every robust arm uses the same clean + three stress",
        "quality gates; `beam_clean` omits stress at selection and is tested under stress afterward.",
        "",
        "The size objective requires ≥10% file reduction, ≤1 percentage point accuracy/macro-F1 loss",
        "and ≤5 percentage points per-class recall loss in every scenario. **There is no latency gate**",
        "in this protocol. Smaller candidates can be slower. Calibration uses subject 5, validation",
        "subject 6, test subjects 7–8 (2,280 windows). These test subjects appeared in earlier studies;",
        "this is not a fresh external test or validation on ORBIT hardware.",
        "",
        "Input tests are noise σ=0.05, offset +0.10 in standardized feature units, and training-mean",
        "imputation of five statistics for the first channel. They are not raw-sensor failure simulations.",
        "",
    ]
    for platform_name, record in records:
        lines += [
            f"## {platform_name} · {record['environment']['machine']}",
            "",
            f"Python {record['environment']['python']}; ONNX Runtime {record['environment']['onnxruntime']}.",
            "Source implementation commit: `" + record["source_commit"] + "`.",
            "",
            "| Model | Search | Attempts | Search seconds | Selected | File reduction | Test quality | p50 / FP32 |",
            "|---|---|---:|---:|---|---:|---|---:|",
        ]
        for row in record["runs"]:
            for arm in record["protocol"]["arms"]:
                v = row["arms"][arm]
                reduction = (
                    f"{100 * (1 - v['bytes'] / row['reference_bytes']):.2f}%"
                    if "bytes" in v
                    else "—"
                )
                ratio = (
                    f"{v['test_timing']['p50_ms'] / row['reference_timing']['p50_ms']:.3f}×"
                    if "test_timing" in v
                    else "—"
                )
                passed = (
                    "PASS"
                    if v.get("test_quality_pass")
                    else "FAIL"
                    if "test" in v
                    else "not selected"
                )
                lines.append(
                    f"| {row['model']} | {arm} | {v['search']['evaluated_candidates']} | "
                    f"{v['search']['elapsed_seconds']:.3f} | {v['selected'] or 'none'} | "
                    f"{reduction} | {passed} | {ratio} |"
                )
        lines += [
            "",
            "A ratio above 1 means **slower** than optimized ORT FP32. Search time includes preparation,",
            "reference evaluation, quantization and candidate evaluation after dataset loading. Equal upper",
            "budgets do not imply equal attempts or equal elapsed time; the legacy list and greedy path can exhaust early.",
            "",
            "### Absolute task quality of beam selections",
            "",
            "The FP32 model can itself lose accuracy under stress. Each cell shows FP32 → candidate accuracy.",
            "",
            "| Model | Clean | Noise | Offset | Channel imputation |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in record["runs"]:
            v = row["arms"]["beam"]
            if "test" not in v:
                lines.append(f"| {row['model']} | not selected | — | — | — |")
                continue
            cases = [v["test"], *v["test"]["robustness"]["scenarios"]]
            values = [
                f"{c['task']['reference']['accuracy'] * 100:.2f}% → {c['task']['candidate']['accuracy'] * 100:.2f}%"
                for c in cases
            ]
            lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
        lines += [
            "",
            "### Matched direct ONNX Runtime recipes",
            "",
            "These are the exact direct dynamic/static recipes inside the candidate pool. Identical selected",
            "graphs are not a Kerneloom execution advantage. Timings of identical binaries can differ due to noise.",
            "",
            "| Model | Direct recipe | Validation stress quality | Test stress quality | File reduction | p50 / FP32 |",
            "|---|---|---|---|---:|---:|",
        ]
        for row in record["runs"]:
            for name, v in row["direct"].items():
                if "test" not in v:
                    lines.append(f"| {row['model']} | {name} | build failed | — | — | — |")
                    continue
                lines.append(
                    f"| {row['model']} | {name} | {'PASS' if v['validation_quality_pass'] else 'FAIL'} | "
                    f"{'PASS' if v['test_quality_pass'] else 'FAIL'} | "
                    f"{100 * (1 - v['bytes'] / row['reference_bytes']):.2f}% | "
                    f"{v['test_timing']['p50_ms'] / row['reference_timing']['p50_ms']:.3f}× |"
                )
        lines += [
            "",
            (
                f"[All candidate records](../experiments/mixed-precision/results-{platform_name}.json) · "
                f"[Complete raw records, gzip](../experiments/mixed-precision/raw-{platform_name}.json.gz)"
            ),
            "",
        ]
    lines += [
        "## What the evidence supports",
        "",
        "- Joint INT8/FP32 assignments, deterministic stress evaluation and saved-policy holdout checks are implemented.",
        "- A separate engineered three-branch regression test requires preserving two sensitive branches together;",
        "  single-node restores fail its fidelity gate while the joint restore passes on separate inputs and halves file size.",
        "  This is a software mechanism test, **not a real-data performance result**.",
        "- In this DSADS study, direct dynamic INT8 already meets the declared task gates. Search cannot earn",
        "  credit for its existing benefits. No reduction in necessary training compute, RAM or energy was established.",
        "- The small three-layer MLP search space is insufficient to validate search efficiency on deep sensor encoders.",
        "  New trained encoders, independent subjects/devices and repeated seeds are needed before a research superiority claim.",
        "",
        "## Reproduction and limitations",
        "",
        "[Protocol, commands and data provenance](../experiments/mixed-precision/README.md). The source",
        "dataset is UCI Daily and Sports Activities, CC BY 4.0, Billur Barshan and Kerem Altun;",
        "DOI [10.24432/C5C59F](https://doi.org/10.24432/C5C59F). No pretrained weights are redistributed.",
        "",
        "Test timing uses fresh processes, one ORT CPU thread, shuffled path order, three rounds with",
        "100 warmup and 1,000 measured invocations each. p50 is the median of round p50s. CPU frequency",
        "and scheduling are uncontrolled; these are local measurements, not a statistical speedup guarantee.",
        "Linux reproduction retrains its references with the original fixed protocol, so cross-platform rows",
        "are not execution of identical model binaries. All labels are assumed unchanged by the declared perturbations.",
        "The source models were not trained for missing sensors; preserving their predictions is not a robustness proof.",
        "",
    ]
    (ROOT.parent.parent / "docs/mixed-precision-results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--platform", choices=("macos", "linux"))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.input:
        if not args.platform:
            parser.error("--platform is required with --input")
        publish(args.input, args.platform, args.source)
    render()
