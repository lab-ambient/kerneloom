"""Run real optimizer candidates; audit decisions without calling its policy helpers."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from kerneloom.contracts import ContractError
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((HERE / "protocol.json").read_text())
    result = {
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "platform": platform.platform(),
        "rows": [],
        "scope": protocol["limitations"],
    }
    for architecture in protocol["architectures"]:
        data = create_demo(args.out / architecture, architecture)
        for policy, limits in protocol["policies"].items():
            directory = args.out / f"{architecture}-{policy}"
            settings = Settings(
                **limits,
                max_candidates=6,
                repeats=30,
                timing_rounds=3,
                include_fp16_storage=True,
                seed=7,
            )
            row = {"architecture": architecture, "policy": policy}
            try:
                report = optimize(
                    data / "model.onnx",
                    data / "calibration.json",
                    data / "validation.json",
                    directory,
                    settings,
                )

                def eligible(candidate, limits=limits, report=report):
                    if candidate["status"] != "ok":
                        return False
                    f = candidate["fidelity"]
                    return (
                        f["exact_outputs_match"]
                        and f["max_relative_l2"] <= limits["max_relative_l2"]
                        and f["min_cosine"] >= limits["min_cosine"]
                        and candidate["size_bytes"]
                        <= report["baseline"]["size_bytes"] * (1 - limits["min_size_reduction"])
                        and candidate["size_bytes"] < report["baseline"]["size_bytes"]
                    )

                allowed = [c for c in report["candidates"] if eligible(c)]
                expected = min(allowed, key=lambda c: c["size_bytes"])["name"] if allowed else None
                built = [c for c in report["candidates"] if c["status"] == "ok"]
                naive = min(built, key=lambda c: c["size_bytes"]) if built else None
                row.update(
                    report=report,
                    oracle_selected=expected,
                    selection_agrees=expected == report["selected"],
                    artifact_presence_agrees=(directory / "selected.onnx").exists()
                    == bool(expected),
                    ungated_selected=naive["name"] if naive else None,
                    ungated_violates_budget=not eligible(naive) if naive else None,
                )
                if expected:
                    target = directory / "selected.onnx"
                    row["heldout"] = evaluate(
                        data / "model.onnx", target, data / "test.json", directory
                    )
                    try:
                        evaluate(data / "model.onnx", target, data / "validation.json", directory)
                        row["validation_reuse_rejected"] = False
                    except ContractError as error:
                        row["validation_reuse_rejected"] = "overlap" in str(error)
                        row["validation_reuse_error"] = str(error)
            except Exception as error:  # noqa: BLE001 -- retain every failed experimental arm
                row["execution_error"] = repr(error)
            result["rows"].append(row)
            (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
            print(
                architecture,
                policy,
                row.get("selection_agrees"),
                row.get("execution_error", ""),
                flush=True,
            )
    print(args.out / "results.json")


if __name__ == "__main__":
    main()
