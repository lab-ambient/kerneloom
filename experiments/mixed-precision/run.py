"""Frozen search comparison using existing DSADS models. No training dependency."""

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kerneloom.contracts import Dataset, inspect_model, read_json, session, sha256, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate
from kerneloom.metrics import benchmark
from kerneloom.policy import quality_pass

ROOT = Path(__file__).resolve().parent


def measure_worker(args):
    info = inspect_model(args.model)
    data = Dataset(args.data, info["inputs"])
    start = time.perf_counter()
    sess = session(args.model)
    load_seconds = time.perf_counter() - start
    rounds = [benchmark(sess, data, repeats=1000, warmup=100) for _ in range(3)]
    write_json(
        args.out,
        {
            "sha256": info["sha256"],
            "load_seconds": load_seconds,
            "p50_ms": float(np.median([r["p50_ms"] for r in rounds])),
            "p95_ms": float(np.median([r["p95_ms"] for r in rounds])),
            "rounds": rounds,
            "threads": 1,
            "scope": "fresh process, session.run; excludes preprocessing/loading",
        },
    )


def compact_metrics(value):
    result = {"fidelity": value["fidelity"]}
    if "task" in value:
        result["task"] = {
            key: value["task"][key]
            for key in (
                "reference",
                "candidate",
                "accuracy_delta",
                "macro_f1_delta",
                "prediction_agreement",
            )
        }
    if "robustness" in value:
        result["robustness"] = {
            "suite_sha256": value["robustness"]["suite_sha256"],
            "scenarios": [
                dict(name=c["name"], **compact_metrics(c)) for c in value["robustness"]["scenarios"]
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.model:
        measure_worker(args)
        return
    if args.source is None:
        parser.error("--source is required")
    if args.out.exists():
        parser.error("use a fresh output directory")
    args.out.mkdir(parents=True)
    protocol = read_json(ROOT / "protocol.json")
    settings = Settings(
        calibration_count=protocol["calibration_count"],
        seed=protocol["seed"],
        repeats=protocol["selection_repeats"],
        warmup=protocol["selection_warmup"],
        timing_rounds=protocol["timing_rounds"],
        max_candidates=protocol["candidate_budget"],
        beam_width=protocol["beam_width"],
        quality_policy=protocol["quality_policy"],
        min_size_reduction=protocol["min_size_reduction"],
        max_accuracy_drop=protocol["max_accuracy_drop"],
        max_macro_f1_drop=protocol["max_macro_f1_drop"],
        max_class_recall_drop=protocol["max_class_recall_drop"],
    )
    result = {
        "protocol": protocol,
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "stress_suite": read_json(ROOT / "stress.json"),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
        },
        "source_results_sha256": sha256(args.source / "results.json"),
        "runs": [],
    }
    result["source_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
    ).strip()
    for model_name in protocol["model_names"]:
        graph = args.source / model_name / "reference.onnx"
        root = args.out / model_name
        root.mkdir()
        row = {
            "model": model_name,
            "reference_sha256": sha256(graph),
            "reference_bytes": graph.stat().st_size,
            "arms": {},
            "direct": {},
        }
        reports = {}
        # Shuffled, predeclared arm order reduces systematic thermal/order bias.
        for arm in np.random.default_rng(protocol["seed"]).permutation(protocol["arms"]):
            print(model_name, arm, "validation search", flush=True)
            config = replace(settings, search_strategy="beam" if arm == "beam_clean" else arm)
            report = optimize(
                graph,
                args.source / "calibration.json",
                args.source / "validation.json",
                root / arm,
                config,
                labels=args.source / "validation-labels.json",
                classification_output="values",
                stress_suite=None if arm == "beam_clean" else ROOT / "stress.json",
            )
            reports[arm] = report
            row["arms"][arm] = {
                "selected": report["selected"],
                "search": report["search"],
                "settings": report["settings"],
                "candidates": report["candidates"],
            }
        # All selections are finalized before opening final-test labels in this model.
        reference = evaluate(
            graph,
            graph,
            args.source / "test.json",
            labels=args.source / "test-labels.json",
            classification_output="values",
            stress_suite=ROOT / "stress.json",
        )
        row["reference_test"] = compact_metrics(reference)
        paths = {"fp32": graph}
        for arm, report in reports.items():
            if not report["selected"]:
                continue
            path = root / arm / "selected.onnx"
            kwargs = {"labels": args.source / "test-labels.json", "classification_output": "values"}
            heldout = evaluate(graph, path, args.source / "test.json", root / arm, **kwargs)
            if arm == "beam_clean":
                # Provenance checked above; additional stress is explicitly post-selection ablation.
                heldout = evaluate(
                    graph,
                    path,
                    args.source / "test.json",
                    stress_suite=ROOT / "stress.json",
                    **kwargs,
                )
            row["arms"][arm]["test"] = compact_metrics(heldout)
            row["arms"][arm]["test_quality_pass"] = quality_pass(heldout, settings)
            row["arms"][arm]["bytes"] = path.stat().st_size
            paths[arm] = path
        # These are the exact direct ORT recipes used in the search, not a weaker baseline.
        for name in ("dynamic_int8", "static_stratified"):
            candidate = next(c for c in reports["recipes"]["candidates"] if c["name"] == name)
            if candidate["status"] != "ok":
                row["direct"][name] = {"error": candidate.get("error")}
                continue
            path = root / "recipes" / f"{name}.onnx"
            heldout = evaluate(
                graph,
                path,
                args.source / "test.json",
                root / "recipes",
                labels=args.source / "test-labels.json",
                classification_output="values",
            )
            row["direct"][name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "test": compact_metrics(heldout),
                "test_quality_pass": quality_pass(heldout, settings),
                "validation_quality_pass": candidate["quality_pass"],
            }
            paths[name] = path
        for name in np.random.default_rng(protocol["seed"]).permutation(list(paths)):
            output = root / f"{name}-timing.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--model",
                    str(paths[name]),
                    "--data",
                    str(args.source / "test.json"),
                    "--out",
                    str(output),
                ],
                check=True,
            )
            timing = read_json(output)
            if name == "fp32":
                row["reference_timing"] = timing
            elif name in row["arms"]:
                row["arms"][name]["test_timing"] = timing
            else:
                row["direct"][name]["test_timing"] = timing
        result["runs"].append(row)
        write_json(args.out / "results.json", result)
    print(json.dumps({"results": str(args.out / "results.json"), "models": len(result["runs"])}))


if __name__ == "__main__":
    main()
