"""Reuse measured candidates under new budgets without claiming a fresh hardware run."""

import copy
import re
import shutil
from dataclasses import asdict
from pathlib import Path

from .contracts import ContractError, output_directory, read_json, sha256, write_json
from .engine import Settings, choose, report_html
from .evaluation import validate_run_report
from .policy import quality_pass, resource_pass

BUDGET_KEYS = {
    "objective",
    "max_relative_l2",
    "min_cosine",
    "max_accuracy_drop",
    "max_macro_f1_drop",
    "max_class_recall_drop",
    "min_accuracy",
    "max_latency_ratio",
    "max_round_latency_ratio",
    "min_size_reduction",
}


def reselect(source, destination, budgets):
    source = Path(source).resolve()
    if not isinstance(budgets, dict) or set(budgets) - BUDGET_KEYS:
        raise ContractError(
            "Only selection budgets may change; data, recipes and quality policy stay fixed"
        )
    report_hash = sha256(source / "report.json")
    original = read_json(source / "report.json")
    if sha256(source / "report.json") != report_hash:
        raise ContractError("Source report changed while reading")
    validate_run_report(original)
    settings = Settings(**{**original["settings"], **budgets})
    settings.validate()
    # Only completed reports are reusable; arbitrary directory entries are never copied.
    if original.get("status") not in {"selected", "no_feasible_candidate"}:
        raise ContractError("A completed optimization run is required")
    names = set()
    checked = []
    for candidate in original["candidates"]:
        name = candidate["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ContractError("Invalid or duplicate candidate name")
        names.add(name)
        if candidate["status"] == "ok":
            file = source / (name + ".onnx")
            if file.is_symlink() or not file.is_file() or sha256(file) != candidate["sha256"]:
                raise ContractError("Candidate bytes no longer match recorded evidence")
            if file.stat().st_size != candidate["size_bytes"]:
                raise ContractError("Candidate size differs from evidence")
            checked.append((file, candidate["sha256"]))
    report = copy.deepcopy(original)
    report["settings"] = asdict(settings)
    for candidate in report["candidates"]:
        if candidate["status"] == "ok":
            candidate["quality_pass"] = quality_pass(candidate, settings)
            candidate["resource_pass"] = resource_pass(candidate, report["baseline"], settings)
    report["selected"] = choose(report["candidates"], report["baseline"], settings)
    report["status"] = "selected" if report["selected"] else "no_feasible_candidate"
    report["reselection"] = {
        "source_report_sha256": report_hash,
        "source_settings": original["settings"],
        "budget_changes": budgets,
        "candidate_builds": 0,
        "timing_reused": True,
        "scope": "Selection within the recorded candidate set; no fresh search, timing or independent evaluation.",
    }
    with output_directory(destination) as target:
        for file, checksum in checked:
            shutil.copyfile(file, target / file.name)
            if sha256(target / file.name) != checksum:
                raise ContractError("Candidate changed while copying")
        if report["selected"]:
            shutil.copyfile(target / (report["selected"] + ".onnx"), target / "selected.onnx")
        write_json(target / "report.json", report)
        (target / "report.html").write_text(report_html(report))
    return report
