"""Fixed-budget search comparison on existing real models. All failures retained."""

import gzip
import json
import platform
import time
from pathlib import Path

import numpy as np

from kerneloom.contracts import Dataset, inspect_model, session, sha256
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate
from kerneloom.metrics import benchmark

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
protocol = json.loads((HERE / "protocol.json").read_text())
work = ROOT / "artifacts/layer-allocation-int8-v1"
work.mkdir(exist_ok=False)
result = {
    "protocol_sha256": sha256(HERE / "protocol.json"),
    "platform": platform.platform(),
    "runs": [],
}
complete = []
rng = np.random.default_rng(20261206)
for dataset, folder in [("har", "frozen-har-verified"), ("dsads", "sequence-dsads-v1")]:
    data = ROOT / "artifacts" / folder
    for architecture in ["cnn", "tcn"]:
        for seed in [7, 19]:
            model = data / f"{architecture}-seed-{seed}/reference.onnx"
            case = work / f"{dataset}-{architecture}-{seed}"
            case.mkdir()
            entry = {
                "dataset": dataset,
                "architecture": architecture,
                "seed": seed,
                "model_sha256": sha256(model),
                "arms": {},
            }
            paths = {"reference": model}
            for arm in rng.permutation(protocol["arms"]):
                started = time.perf_counter()
                report = optimize(
                    model,
                    data / "calibration.json",
                    data / "validation.json",
                    case / arm,
                    Settings(**protocol["settings"], search_strategy=str(arm)),
                    labels=data / "validation-labels.json",
                    classification_output="logits",
                )
                arm_result = {
                    "selected": report["selected"],
                    "search_seconds": time.perf_counter() - started,
                    "attempts": len(report["candidates"]),
                    "failed_attempts": sum(c["status"] != "ok" for c in report["candidates"]),
                    "baseline_size": report["baseline"]["size_bytes"],
                }
                raw = {"case": case.name, "arm": str(arm), "report": report}
                if report["selected"]:
                    selected = next(
                        c for c in report["candidates"] if c["name"] == report["selected"]
                    )
                    test = evaluate(
                        model,
                        case / arm / "selected.onnx",
                        data / "test.json",
                        case / arm,
                        labels=data / "test-labels.json",
                        classification_output="logits",
                    )
                    raw["test"] = test
                    arm_result.update(
                        size_bytes=selected["size_bytes"],
                        quality_pass=test["quality_pass"],
                        task=test["task"],
                        rank_assignment=selected.get("rank_assignment"),
                    )
                    paths[str(arm)] = case / arm / "selected.onnx"
                entry["arms"][str(arm)] = arm_result
                complete.append(raw)
            held = Dataset(data / "test.json", inspect_model(model)["inputs"])
            sessions = {arm: session(path) for arm, path in paths.items()}
            timings = {arm: [] for arm in paths}
            for _ in range(5):
                for arm in rng.permutation(list(paths)):
                    timings[str(arm)].append(
                        benchmark(sessions[str(arm)], held, repeats=500, warmup=50)
                    )
            entry["paired_timing"] = timings
            result["runs"].append(entry)
            (work / "partial.json").write_text(json.dumps(result, indent=2) + "\n")
            print(
                case.name,
                {
                    k: (v["selected"], v.get("size_bytes"), v.get("quality_pass"))
                    for k, v in entry["arms"].items()
                },
                flush=True,
            )
archive = gzip.compress(json.dumps(complete, sort_keys=True).encode(), mtime=0)
(HERE / "complete-results.json.gz").write_bytes(archive)
result["complete_sha256"] = sha256(HERE / "complete-results.json.gz")
(HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
