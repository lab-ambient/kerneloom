"""Compare the added storage candidate using the exact saved v1 references.

This is a development follow-up, not a claim of new, never-seen test subjects.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from run import ROOT, compact_task

from kerneloom.contracts import sha256, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate
from kerneloom.policy import quality_pass
from kerneloom.storage import fp16_weight_storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use fresh output directory")
    args.out.mkdir(parents=True)
    protocol = json.loads((ROOT / "protocol-storage.json").read_text())
    previous = json.loads((args.previous / "results.json").read_text())
    result = {k: previous[k] for k in ("schema_version", "dataset", "environment")}
    result.update(
        protocol=protocol,
        protocol_sha256=sha256(ROOT / "protocol-storage.json"),
        previous_results_sha256=sha256(args.previous / "results.json"),
        runs=[],
    )
    settings = Settings(
        calibration_count=128,
        max_candidates=7,
        repeats=1000,
        warmup=100,
        timing_rounds=5,
        quality_policy="classification",
        max_accuracy_drop=0.01,
        max_macro_f1_drop=0.01,
        max_class_recall_drop=0.05,
        max_latency_ratio=1.05,
        min_size_reduction=0.1,
        include_fp16_storage=True,
    )
    for prior in previous["runs"]:
        name = prior["name"]
        source = args.previous / name
        run = args.out / name
        run.mkdir()
        from dataclasses import replace

        config = replace(settings, seed=prior["seed"])
        graph = source / "reference.onnx"
        print(name, "validation-only selection", flush=True)
        report = optimize(
            graph,
            args.previous / "calibration.json",
            args.previous / "validation.json",
            run / "optimization",
            config,
            labels=args.previous / "validation-labels.json",
            classification_output="values",
        )
        row = {
            k: prior[k]
            for k in (
                "name",
                "architecture",
                "seed",
                "training_seconds",
                "warnings",
                "conversion_max_abs_error",
            )
        }
        row.update(
            selection={k: report[k] for k in ("status", "selected", "settings")},
            candidates=[
                {
                    k: c[k]
                    for k in (
                        "name",
                        "status",
                        "quality_pass",
                        "resource_pass",
                        "size_bytes",
                        "timing",
                        "fidelity",
                        "error",
                    )
                    if k in c
                }
                | ({"task": compact_task(c["task"])} if "task" in c else {})
                for c in report["candidates"]
            ],
            results={},
        )
        direct = run / "direct-fp16-storage.onnx"
        fp16_weight_storage(source / "prepared.onnx", direct)
        paths = {
            "ort_fp32": graph,
            "ort_dynamic": source / "direct-dynamic.onnx",
            "ort_static": source / "direct-static.onnx",
            "direct_fp16_storage": direct,
        }
        if report["selected"]:
            paths["kerneloom_selected"] = run / "optimization/selected.onnx"
        for key, path in paths.items():
            evaluation = evaluate(
                graph,
                path,
                args.previous / "test.json",
                run / "optimization" if key == "kerneloom_selected" else None,
                labels=args.previous / "test-labels.json",
                classification_output="values",
            )
            row["results"][key] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "task": compact_task(evaluation["task"]),
                "fidelity": evaluation["fidelity"],
            }
        row["direct_storage_matches_recipe"] = sha256(direct) == sha256(
            run / "optimization/fp16_storage.onnx"
        )
        for key in np.random.default_rng(prior["seed"]).permutation(list(paths)):
            dest = run / f"{key}-worker.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--worker",
                    str(paths[key].resolve()),
                    "--inputs",
                    str((args.previous / "test-inputs.npy").resolve()),
                    "--out",
                    str(dest.resolve()),
                ],
                check=True,
            )
            row["results"][key]["isolated_measurement"] = json.loads(dest.read_text())
        row["test_quality_pass"] = None
        if report["selected"]:
            selected = row["results"]["kerneloom_selected"]
            row["test_quality_pass"] = quality_pass(
                {"fidelity": selected["fidelity"], "task": selected["task"]}, config
            )
            row["test_latency_ratio"] = (
                selected["isolated_measurement"]["p50_ms"]
                / row["results"]["ort_fp32"]["isolated_measurement"]["p50_ms"]
            )
            row["test_resource_pass"] = row[
                "test_latency_ratio"
            ] <= config.max_latency_ratio and selected["bytes"] <= row["results"]["ort_fp32"][
                "bytes"
            ] * (1 - config.min_size_reduction)
        result["runs"].append(row)
        write_json(args.out / "results.json", result)
        print(
            json.dumps(
                {
                    "name": name,
                    "selected": report["selected"],
                    "test_quality_pass": row["test_quality_pass"],
                    "test_latency_ratio": row.get("test_latency_ratio"),
                    "test_resource_pass": row.get("test_resource_pass"),
                    "rows": {
                        k: {
                            "accuracy": v["task"]["candidate"]["accuracy"],
                            "bytes": v["bytes"],
                            "p50_ms": v["isolated_measurement"]["p50_ms"],
                        }
                        for k, v in row["results"].items()
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
