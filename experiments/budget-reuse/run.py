"""Fixed-budget replay study on frozen real sequence classifiers."""

import copy
import gzip
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

from kerneloom.engine import Settings, choose, optimize
from kerneloom.evaluation import evaluate
from kerneloom.reselection import reselect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def publish(results):
    raw = (json.dumps(results, indent=2, allow_nan=False) + "\n").encode()
    archive = HERE / "complete-results.json.gz"
    archive.write_bytes(gzip.compress(raw, mtime=0))
    summary = copy.deepcopy(results)
    summary["complete_results"] = {
        "file": archive.name,
        "sha256": sha(archive),
        "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
    }
    for run in summary["runs"]:
        for budget in run["budgets"]:
            for key in ["fresh_report", "replay_report"]:
                report = budget.pop(key)
                budget[key.replace("report", "candidates")] = [
                    {
                        field: candidate[field]
                        for field in [
                            "name",
                            "status",
                            "sha256",
                            "size_bytes",
                            "quality_pass",
                            "resource_pass",
                            "error",
                        ]
                        if field in candidate
                    }
                    for candidate in report["candidates"]
                ]
            for key in ["fresh_test", "replay_test"]:
                if key in budget:
                    budget[key]["data"] = {
                        k: v
                        for k, v in budget[key]["data"].items()
                        if k not in {"ids", "sample_ids", "input_fingerprints", "samples"}
                    }
    save(HERE / "results.json", summary)


def main():
    work = ROOT / "artifacts/budget-reuse-v1"
    work.mkdir(exist_ok=False)
    results = {
        "protocol_sha256": sha(HERE / "protocol.json"),
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "platform": platform.platform(),
        "runs": [],
    }
    for dataset, folder in [("uci-har", "frozen-har-verified"), ("dsads", "sequence-dsads-v1")]:
        data = ROOT / "artifacts" / folder
        for arch in ["cnn", "tcn"]:
            model = data / f"{arch}-seed-7/reference.onnx"
            case = work / f"{dataset}-{arch}"
            case.mkdir()
            entry = {
                "dataset": dataset,
                "architecture": arch,
                "model_sha256": sha(model),
                "data_hashes": {
                    p: sha(data / p)
                    for p in [
                        "calibration.json",
                        "calibration.npz",
                        "validation.json",
                        "validation.npz",
                        "validation-labels.json",
                        "test.json",
                        "test.npz",
                        "test-labels.json",
                    ]
                },
                "budgets": [],
            }
            for index, budget in enumerate(PROTOCOL["budgets"]):
                settings = Settings(**{**PROTOCOL["settings"], **budget})
                start = time.perf_counter()
                fresh = optimize(
                    model,
                    data / "calibration.json",
                    data / "validation.json",
                    case / f"fresh-{index}",
                    settings,
                    labels=data / "validation-labels.json",
                    classification_output="logits",
                )
                fresh_seconds = time.perf_counter() - start
                if index == 0:
                    original = fresh
                start = time.perf_counter()
                reused = reselect(case / "fresh-0", case / f"replay-{index}", budget)
                replay_seconds = time.perf_counter() - start
                manual = choose(
                    original["candidates"],
                    original["baseline"],
                    Settings(**{**original["settings"], **budget}),
                )
                record = {
                    "budget": budget,
                    "fresh_seconds": fresh_seconds,
                    "replay_seconds": replay_seconds,
                    "fresh_selected": fresh["selected"],
                    "replay_selected": reused["selected"],
                    "manual_selected": manual,
                    "manual_agreement": manual == reused["selected"],
                    "fresh_agreement": fresh["selected"] == reused["selected"],
                    "fresh_candidate_builds": len(fresh["candidates"]),
                    "replay_candidate_builds": 0,
                    "fresh_report": fresh,
                    "replay_report": reused,
                }
                for name, report in [("fresh", fresh), ("replay", reused)]:
                    if report["selected"]:
                        run = case / f"{name}-{index}"
                        record[name + "_test"] = evaluate(
                            model,
                            run / "selected.onnx",
                            data / "test.json",
                            run,
                            labels=data / "test-labels.json",
                            classification_output="logits",
                        )
                entry["budgets"].append(record)
                print(
                    dataset,
                    arch,
                    index,
                    fresh["selected"],
                    reused["selected"],
                    round(fresh_seconds, 2),
                    flush=True,
                )
                save(work / "partial-results.json", {**results, "current": entry})
            results["runs"].append(entry)
    publish(results)


if __name__ == "__main__":
    main()
