"""Equal-cap structural comparison; all selection precedes held-out evaluation."""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from kerneloom.contracts import Dataset, inspect_model, read_json, session, sha256, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate
from kerneloom.metrics import benchmark
from kerneloom.policy import quality_pass

ROOT = Path(__file__).resolve().parent


def time_paths(config, output):
    obj = read_json(config)
    data = Dataset(obj["manifest"], inspect_model(obj["paths"]["fp32"])["inputs"])
    sessions = {name: session(path) for name, path in obj["paths"].items()}
    timing = {name: {"sha256": sha256(obj["paths"][name]), "rounds": []} for name in sessions}
    rng = np.random.default_rng(20261203)
    for _ in range(5):
        for name in rng.permutation(list(sessions)):
            timing[name]["rounds"].append(benchmark(sessions[name], data, repeats=1000, warmup=100))
    for value in timing.values():
        value["p50_ms"] = float(np.median([r["p50_ms"] for r in value["rounds"]]))
        value["p95_ms"] = float(np.median([r["p95_ms"] for r in value["rounds"]]))
    write_json(output, timing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timing-config", type=Path)
    args = parser.parse_args()
    if args.timing_config:
        time_paths(args.timing_config, args.out)
        return
    if args.source is None:
        parser.error("--source is required")
    args.out.mkdir(parents=True, exist_ok=False)
    training = read_json(args.source / "training-summary.json")
    protocol = read_json(ROOT / "optimization-protocol.json")
    result = {
        "dataset": training["dataset"],
        "training": training,
        "protocol": protocol,
        "protocol_sha256": sha256(ROOT / "optimization-protocol.json"),
        "stress_suite": read_json(ROOT / "stress.json"),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
        "runs": [],
    }
    settings = Settings(
        calibration_count=protocol["calibration_count"],
        seed=protocol["seed"],
        repeats=protocol["repeats"],
        warmup=protocol["warmup"],
        timing_rounds=protocol["timing_rounds"],
        max_candidates=protocol["candidate_budget"],
        factorization_tokens=protocol["tokens_per_record"],
        objective=protocol["objective"],
        quality_policy=protocol["quality_policy"],
        min_accuracy=protocol["min_accuracy"],
        max_accuracy_drop=protocol["max_accuracy_drop"],
        max_macro_f1_drop=protocol["max_macro_f1_drop"],
        max_class_recall_drop=protocol["max_class_recall_drop"],
        min_size_reduction=protocol["min_size_reduction"],
        max_latency_ratio=protocol["max_latency_ratio"],
        include_fp16_storage=True,
    )
    from dataclasses import replace

    # Stage 1: freeze ALL model/arm selections before evaluating ANY test output.
    for model in training["models"]:
        name = model["name"]
        root = args.out / name
        root.mkdir()
        reference = args.source / name / "reference.onnx"
        row = {
            "name": name,
            "reference_sha256": sha256(reference),
            "reference_bytes": reference.stat().st_size,
            "arms": {},
        }
        for arm in np.random.default_rng(protocol["seed"]).permutation(protocol["arms"]):
            print(training["dataset"], name, arm, "development only", flush=True)
            config = replace(
                settings,
                search_strategy="ort_tuned" if arm == "ort_tuned" else "structural",
                factorization_method="svd" if arm == "svd" else "weighted",
            )
            start = time.perf_counter()
            report = optimize(
                reference,
                args.source / "calibration.json",
                args.source / "validation.json",
                root / arm,
                config,
                labels=args.source / "validation-labels.json",
                classification_output="logits",
                stress_suite=ROOT / "stress.json",
            )
            row["arms"][arm] = {
                "selected": report["selected"],
                "settings": report["settings"],
                "search": report["search"],
                "wall_seconds": time.perf_counter() - start,
                "factorization_profile": report.get("factorization_profile"),
                "candidates": report["candidates"],
            }
        result["runs"].append(row)
        write_json(args.out / "selections.json", result)
    result["selection_record_sha256"] = sha256(args.out / "selections.json")
    # Stage 2: independent test. An unselected arm deploys FP32, never a test-selected fallback.
    for row in result["runs"]:
        name = row["name"]
        reference = args.source / name / "reference.onnx"
        root = args.out / name
        evaluation_args = {
            "labels": args.source / "test-labels.json",
            "classification_output": "logits",
        }
        row["reference_test"] = evaluate(
            reference,
            reference,
            args.source / "test.json",
            stress_suite=ROOT / "stress.json",
            **evaluation_args,
        )
        paths = {"fp32": str(reference.resolve())}
        for arm, value in row["arms"].items():
            if not value["selected"]:
                value["deployment"] = "fp32_fallback"
                value["test"] = row["reference_test"]
                value["bytes"] = row["reference_bytes"]
                paths[arm] = str(reference.resolve())
            else:
                target = root / arm / "selected.onnx"
                value["deployment"] = value["selected"]
                value["test"] = evaluate(
                    reference, target, args.source / "test.json", root / arm, **evaluation_args
                )
                value["bytes"] = target.stat().st_size
                paths[arm] = str(target.resolve())
            value["test_quality_pass"] = quality_pass(value["test"], settings)
        write_json(
            root / "timing-config.json",
            {"manifest": str((args.source / "test.json").resolve()), "paths": paths},
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "run.py"),
                "--timing-config",
                str(root / "timing-config.json"),
                "--out",
                str(root / "timing.json"),
            ],
            check=True,
        )
        row["timing"] = read_json(root / "timing.json")
        direct = row["arms"]["ort_tuned"]
        for arm, value in row["arms"].items():
            ratios = [
                a["p50_ms"] / b["p50_ms"]
                for a, b in zip(
                    row["timing"]["ort_tuned"]["rounds"], row["timing"][arm]["rounds"], strict=True
                )
            ]
            value["comparison_vs_tuned_ort"] = {
                "speedup_p50": row["timing"]["ort_tuned"]["p50_ms"] / row["timing"][arm]["p50_ms"],
                "paired_speedup_range": [min(ratios), max(ratios)],
                "file_reduction": 1 - value["bytes"] / direct["bytes"],
                "strict_win": bool(
                    value["test_quality_pass"]
                    and value["bytes"] <= direct["bytes"] * 0.9
                    and min(ratios) > 1.05
                ),
            }
        print(training["dataset"], name, "independent evaluation complete", flush=True)
        write_json(args.out / "results.json", result)
    print(json.dumps({"complete": str(args.out), "models": len(result["runs"])}))


if __name__ == "__main__":
    main()
