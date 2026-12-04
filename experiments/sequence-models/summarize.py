"""Publish every sequence-study result, retaining lossless raw evidence."""

import argparse
import gzip
import shutil
from pathlib import Path

import numpy as np

from kerneloom.contracts import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parent


def metrics(value):
    task = value["task"]
    a, b = [np.asarray(task[k]["confusion_matrix"]) for k in ("reference", "candidate")]
    support = a.sum(axis=1)
    result = {
        "accuracy": task["candidate"]["accuracy"],
        "reference_accuracy": task["reference"]["accuracy"],
        "macro_f1": task["candidate"]["macro_f1"],
        "reference_macro_f1": task["reference"]["macro_f1"],
        "max_class_recall_drop": float(((a.diagonal() - b.diagonal()) / support).max())
        if np.all(support)
        else None,
        "fidelity": {k: v for k, v in value["fidelity"].items() if k != "by_condition"},
    }
    if "robustness" in value:
        result["stress"] = [
            dict(name=c["name"], **metrics(c)) for c in value["robustness"]["scenarios"]
        ]
    return result


def publish(path, name, confirmation=None):
    raw = read_json(path)
    target = ROOT / f"raw-{name}.json.gz"
    with (
        open(path, "rb") as source,
        open(target, "wb") as sink,
        gzip.GzipFile(filename="", mode="wb", fileobj=sink, mtime=0) as compressed,
    ):
        shutil.copyfileobj(source, compressed)
    record = {k: v for k, v in raw.items() if k not in ("runs", "training")}
    record["training"] = {k: v for k, v in raw["training"].items() if k != "data"}
    record["data"] = {
        k: {field: v[field] for field in ("manifest_sha256", "arrays_sha256", "samples", "groups")}
        for k, v in raw["training"]["data"].items()
    }
    record["raw"] = {
        "file": target.name,
        "sha256": sha256(target),
        "uncompressed_sha256": sha256(path),
    }
    record["runs"] = []
    for row in raw["runs"]:
        compact = {k: v for k, v in row.items() if k not in ("arms", "reference_test")}
        compact["reference_test"] = metrics(row["reference_test"])
        compact["arms"] = {}
        for arm, value in row["arms"].items():
            entry = {k: v for k, v in value.items() if k not in ("candidates", "test")}
            entry["test"] = metrics(value["test"])
            entry["candidates"] = []
            for candidate in value["candidates"]:
                c = {
                    k: v
                    for k, v in candidate.items()
                    if k not in ("fidelity", "task", "robustness", "calibration_ids")
                }
                if "task" in candidate:
                    c["validation"] = metrics(candidate)
                entry["candidates"].append(c)
            compact["arms"][arm] = entry
        record["runs"].append(compact)
    if confirmation:
        record["positive_case_confirmation"] = {
            "model": "cnn-seed-19",
            "timing": read_json(confirmation),
        }
    write_json(ROOT / f"results-{name}.json", record)


def render():
    files = sorted(ROOT.glob("results-*.json"))
    records = [(p.stem.removeprefix("results-"), read_json(p)) for p in files]
    ui = {"records": [], "wins": [], "model_platform_cases": 0}
    lines = [
        "# Trained sequence models: structural compression vs tuned ORT",
        "",
        "**This comparison changes the graph, not only the dtype.** Calibration-weighted low-rank",
        "factors are compared with a 12-candidate direct-ORT grid and ordinary weight-only SVD.",
        "The networks use sensor windows rather than engineered feature vectors. These are small",
        "experimental CNN/TCN/attention models, not foundation encoders or SOTA reproductions.",
        "",
        "Every architecture and seed is included. Test quality covers clean inputs and three stress",
        "scenarios; a strict win needs ≥10% smaller files and >1.05× speedup in every paired round",
        "against the direct-ORT deployment. A faster graph that fails quality is **not a win**.",
        "",
    ]
    for name, record in records:
        strict = sum(
            row["arms"]["weighted"]["comparison_vs_tuned_ort"]["strict_win"]
            for row in record["runs"]
        )
        ui["model_platform_cases"] += len(record["runs"])
        lines += [
            f"## {name}",
            "",
            (
                f"Weighted structural method: **{strict}/{len(record['runs'])} strict wins**. "
                f"Runtime: {record['environment']['machine']}, ORT {record['environment']['onnxruntime']}."
            ),
            "",
            "| Model | Tuned ORT deployment | Weighted deployment | Weighted test quality | Smaller vs ORT | Speedup vs ORT | Every-round speedup range |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for row in record["runs"]:
            direct, weighted = row["arms"]["ort_tuned"], row["arms"]["weighted"]
            comparison = weighted["comparison_vs_tuned_ort"]
            quality = "PASS" if weighted["test_quality_pass"] else "FAIL"
            marker = " **WIN**" if comparison["strict_win"] else ""
            low, high = comparison["paired_speedup_range"]
            lines.append(
                f"| {row['name']}{marker} | {direct['deployment']} | {weighted['deployment']} | {quality} | "
                f"{comparison['file_reduction'] * 100:.2f}% | {comparison['speedup_p50']:.3f}× | {low:.3f}–{high:.3f}× |"
            )
            entry = {
                "record": name,
                "model": row["name"],
                "direct": direct["deployment"],
                "weighted": weighted["deployment"],
                "quality_pass": weighted["test_quality_pass"],
                "strict_win": comparison["strict_win"],
                "reduction": comparison["file_reduction"],
                "speedup": comparison["speedup_p50"],
                "direct_bytes": direct["bytes"],
                "weighted_bytes": weighted["bytes"],
                "direct_p50_ms": row["timing"]["ort_tuned"]["p50_ms"],
                "weighted_p50_ms": row["timing"]["weighted"]["p50_ms"],
                "direct_accuracy": direct["test"]["accuracy"],
                "weighted_accuracy": weighted["test"]["accuracy"],
            }
            ui["records"].append(entry)
            if comparison["strict_win"]:
                ui["wins"].append(entry)
        lines += [
            "",
            "Speedup is ORT p50 / candidate p50; below 1 means slower. Negative file reduction means larger.",
            "`fp32_fallback` means the validation search selected nothing; its reported quality may itself fail",
            "the absolute 75% floor. Noise between measurements of identical graphs is not an algorithm benefit.",
            "",
            "### All three arms, costs and independent quality",
            "",
            "| Model | Arm | Attempts | Search seconds | Bytes | Test p50 ms | Clean accuracy | Worst stress accuracy | Test quality |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in record["runs"]:
            for arm in record["protocol"]["arms"]:
                value = row["arms"][arm]
                worst = min(c["accuracy"] for c in value["test"]["stress"])
                lines.append(
                    f"| {row['name']} | {arm} | {value['search']['evaluated_candidates']} | {value['wall_seconds']:.3f} | "
                    f"{value['bytes']:,} | {row['timing'][arm]['p50_ms']:.6f} | {value['test']['accuracy'] * 100:.2f}% | "
                    f"{worst * 100:.2f}% | {'PASS' if value['test_quality_pass'] else 'FAIL'} |"
                )
        if "positive_case_confirmation" in record:
            confirmation = record["positive_case_confirmation"]
            timing = confirmation["timing"]
            ratios = [
                a["p50_ms"] / b["p50_ms"]
                for a, b in zip(
                    timing["ort_tuned"]["rounds"], timing["weighted"]["rounds"], strict=True
                )
            ]
            lines += [
                "",
                (
                    f"**Separate-process confirmation, {confirmation['model']}:** paired speedups "
                    f"{min(ratios):.3f}–{max(ratios):.3f}×; median {float(np.median(ratios)):.3f}×. "
                    "The model, thresholds and selection were unchanged. This is a repeat on the same host, not new task data."
                ),
            ]
        lines += [
            "",
            (
                f"[Every candidate](../experiments/sequence-models/results-{name}.json) · "
                f"[Lossless raw evidence](../experiments/sequence-models/raw-{name}.json.gz)"
            ),
            "",
        ]
    lines += [
        "## What the negative cases tell us",
        "",
        "For HAR CNN seed 19 on Linux, the same energy-0.999 factor/INT8 candidate is 40,367 bytes",
        "and passes validation quality, but its validation p50 is 0.024787 ms. The weighted arm chooses",
        "a faster direct recipe. Compression alone does not establish a latency win; operator dispatch,",
        "QDQ and backend implementation are possible contributors, not profiled causal conclusions.",
        "",
        "HAR TCN seed 19 selects a smaller/faster factor graph on both hosts but loses too much test",
        "quality. Several other models fail the absolute stress floor even in FP32. This motivates",
        "validation-driven layer/rank allocation and stronger base models, not relaxing thresholds on test.",
        "The attention cases do not demonstrate structural gains. Established pretrained encoders and",
        "embedding/retrieval tasks still need independent evidence; these small classifiers do not cover them.",
        "",
        "## How strong is this evidence?",
        "",
        "The study demonstrates a concrete structural-optimization capability and a narrow measured benefit",
        "where one is marked WIN. It does **not** establish a general advantage, original SVD mathematics,",
        "universal robustness, or comprehensive model coverage. Failures and fallbacks are not removed.",
        "",
        "The 12 models cover two datasets, three architectures and two seeds. All use the same frozen binaries",
        "and exact input fingerprints across platform reproductions. HAR has 2,947 test windows; DSADS has",
        "2,280. Per-channel normalization fits training data only. These public test subjects were used in",
        "earlier feature-model studies, so this is not a new external cohort. Architectures and training",
        "epochs were fixed; no test-driven reselection is performed. The pre-protocol pilot is disclosed.",
        "",
        "Clean and every stress scenario must have ≥75% accuracy, ≤1 percentage point accuracy/macro-F1",
        "loss versus FP32 and ≤5 points per-class recall loss. Labels are assumed invariant under standardized",
        "noise, gain and channel imputation. FP32 can itself fail this requirement. Stress scenarios are not",
        "a physical failure simulator or evidence of health/clinical validity.",
        "",
        "All arms share six direct candidates and the same 12-attempt cap. The direct arm spends six more",
        "on ORT calibration/dtype/range choices; structural arms spend six on energy/rank representations.",
        "Profiling/SVD cost is included in wall time. Quantization, storage and execution use the same ORT",
        "backend. The new work is the calibration-aware graph rewrite and its measured selection, not a faster kernel.",
        "",
        "Five timing rounds are interleaved and shuffled, one ORT thread, 100 warmups and 1,000 invocations",
        "per path per round. This excludes loading, preprocessing, model training and startup. CPU frequency",
        "is uncontrolled; the per-round criterion is not a statistical confidence interval or device guarantee.",
        "",
        (
            "[Reproduce from frozen checkpoints](../experiments/sequence-models/README.md) · "
            "[Algorithm and supported operators](structural-compression.md). Remaining work includes established"
        ),
        "pretrained sensor encoders, new external cohorts, retrieval/embedding tasks, mobile targets, memory/energy",
        "measurements and architecture-aware rank allocation. This framework remains experimental.",
        "",
    ]
    (ROOT.parent.parent / "docs/sequence-results.md").write_text("\n".join(lines))
    write_json(ROOT.parent.parent / "website/lib/sequence-data.json", ui)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    if args.input:
        if not args.name or args.name not in (
            "macos-har",
            "macos-dsads",
            "linux-har",
            "linux-dsads",
        ):
            parser.error("name must identify platform and dataset")
        publish(args.input, args.name, args.confirmation)
    render()
