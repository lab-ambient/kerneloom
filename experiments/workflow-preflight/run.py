"""Functional parity with the manual optimize/evaluate API; not a user study."""

import gzip
import hashlib
import json
import platform
from pathlib import Path

from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate
from kerneloom.workflow import workflow

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    work = ROOT / "artifacts/workflow-preflight-v1"
    work.mkdir(exist_ok=False)
    protocol = json.loads((HERE.parent / "budget-reuse/protocol.json").read_text())
    settings = {**protocol["settings"], **protocol["budgets"][0]}
    complete = []
    results = {
        "platform": platform.platform(),
        "scope": "Functional parity, not external adoption or speed evidence",
        "runs": [],
    }
    for dataset, folder in [("har", "frozen-har-verified"), ("dsads", "sequence-dsads-v1")]:
        data = ROOT / "artifacts" / folder
        for architecture in ("cnn", "tcn"):
            case = work / f"{dataset}-{architecture}"
            case.mkdir()
            model = data / f"{architecture}-seed-7/reference.onnx"
            config = {
                "version": 1,
                "model": str(model),
                "settings": settings,
                "classification_output": "logits",
                **{r: str(data / f"{r}.json") for r in ("calibration", "validation", "test")},
                **{r + "_labels": str(data / f"{r}-labels.json") for r in ("validation", "test")},
            }
            path = case / "config.json"
            path.write_text(json.dumps(config))
            automated = workflow(path, case / "workflow")
            manual = optimize(
                model,
                data / "calibration.json",
                data / "validation.json",
                case / "manual",
                Settings(**settings),
                labels=data / "validation-labels.json",
                classification_output="logits",
            )
            entry = {
                "dataset": dataset,
                "architecture": architecture,
                "workflow": automated,
                "manual_selected": manual["selected"],
                "selection_agreement": automated["selected"] == manual["selected"],
            }
            if manual["selected"]:
                reference = evaluate(
                    model,
                    case / "manual/selected.onnx",
                    data / "test.json",
                    case / "manual",
                    labels=data / "test-labels.json",
                    classification_output="logits",
                )
                observed = json.loads((case / "workflow/evaluation.json").read_text())
                entry["held_out_quality_agreement"] = (
                    observed["quality_pass"] == reference["quality_pass"]
                )
                entry["task_metrics_identical"] = observed["task"] == reference["task"]
                entry["test_quality_pass"] = observed["quality_pass"]
            entry["workflow"]["directory"] = str(case.relative_to(ROOT) / "workflow")
            complete.append(
                {
                    "case": case.name,
                    **{
                        str(f.relative_to(case)): json.loads(f.read_text())
                        for f in case.rglob("*.json")
                        if f.name
                        in {"report.json", "preflight.json", "evaluation.json", "workflow.json"}
                    },
                }
            )
            results["runs"].append(entry)
            print(dataset, architecture, entry["selection_agreement"], flush=True)
    archive = gzip.compress(json.dumps(complete, sort_keys=True).encode(), mtime=0)
    (HERE / "complete-results.json.gz").write_bytes(archive)
    results["archive_sha256"] = hashlib.sha256(archive).hexdigest()
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
