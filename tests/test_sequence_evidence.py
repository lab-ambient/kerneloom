"""Audit published benchmark artifacts independently of the rendering code."""

import gzip
import hashlib
from pathlib import Path

import pytest

from kerneloom.contracts import read_json, sha256

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/sequence-models"
NAMES = [f"{platform}-{dataset}" for platform in ("macos", "linux") for dataset in ("har", "dsads")]


def passes(metrics, settings):
    return all(
        case["fidelity"]["exact_outputs_match"]
        and case["accuracy"] >= settings["min_accuracy"]
        and case["reference_accuracy"] - case["accuracy"] <= settings["max_accuracy_drop"] + 1e-12
        and case["reference_macro_f1"] - case["macro_f1"] <= settings["max_macro_f1_drop"] + 1e-12
        and case["max_class_recall_drop"] is not None
        and case["max_class_recall_drop"] <= settings["max_class_recall_drop"] + 1e-12
        for case in [metrics, *metrics["stress"]]
    )


@pytest.mark.parametrize("name", NAMES)
def test_published_sequences_keep_all_arms_and_match_quality_and_win_definitions(name):
    record = read_json(STUDY / f"results-{name}.json")
    assert record["protocol_sha256"] == sha256(STUDY / "optimization-protocol.json")
    assert len(record["runs"]) == 6
    source = read_json(STUDY / "checkpoints" / record["dataset"] / "manifest.json")
    references = {m["name"]: m["sha256"] for m in source["models"]}
    assert {r["name"]: r["reference_sha256"] for r in record["runs"]} == references
    for row in record["runs"]:
        assert set(row["arms"]) == {"ort_tuned", "svd", "weighted"}
        direct = row["arms"]["ort_tuned"]
        for arm, value in row["arms"].items():
            assert value["search"]["evaluated_candidates"] == len(value["candidates"]) == 12
            assert len(value["test"]["stress"]) == 3
            assert value["test_quality_pass"] == passes(value["test"], value["settings"])
            for original, candidate in zip(
                direct["candidates"][:6], value["candidates"][:6], strict=True
            ):
                assert original["name"] == candidate["name"]
                assert original["recipe_options"] == candidate["recipe_options"]
                assert original.get("sha256") == candidate.get("sha256")
            if value["selected"] is None:
                assert value["deployment"] == "fp32_fallback"
                assert row["timing"][arm]["sha256"] == row["reference_sha256"]
            else:
                selected = next(c for c in value["candidates"] if c["name"] == value["selected"])
                assert selected["quality_pass"] and selected["resource_pass"]
                assert row["timing"][arm]["sha256"] == selected["sha256"]
            ratios = [
                a["p50_ms"] / b["p50_ms"]
                for a, b in zip(
                    row["timing"]["ort_tuned"]["rounds"], row["timing"][arm]["rounds"], strict=True
                )
            ]
            assert len(ratios) == 5
            comparison = value["comparison_vs_tuned_ort"]
            assert comparison["paired_speedup_range"] == [min(ratios), max(ratios)]
            assert comparison["file_reduction"] == 1 - value["bytes"] / direct["bytes"]
            assert comparison["strict_win"] == (
                passes(value["test"], value["settings"])
                and value["bytes"] <= direct["bytes"] * 0.9
                and min(ratios) > 1.05
            )


@pytest.mark.parametrize("name", NAMES)
def test_lossless_evidence_has_both_recorded_hashes(name):
    record = read_json(STUDY / f"results-{name}.json")
    path = STUDY / record["raw"]["file"]
    assert sha256(path) == record["raw"]["sha256"]
    with gzip.open(path, "rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == record["raw"]["uncompressed_sha256"]
        )


def test_platforms_reuse_exact_inputs_and_confirmation_reuses_selected_graphs():
    for dataset in ("har", "dsads"):
        a, b = [
            read_json(STUDY / f"results-{platform}-{dataset}.json")
            for platform in ("macos", "linux")
        ]
        assert a["data"] == b["data"]
    record = read_json(STUDY / "results-macos-har.json")
    confirmation = record["positive_case_confirmation"]
    row = next(r for r in record["runs"] if r["name"] == confirmation["model"])
    for arm, timing in confirmation["timing"].items():
        assert timing["sha256"] == row["timing"][arm]["sha256"]
    ui = read_json(ROOT / "website/lib/sequence-data.json")
    assert ui["model_platform_cases"] == len(ui["records"]) == 24
    assert len(ui["wins"]) == 1
    assert ui["wins"][0]["record"] == "macos-har"
    assert ui["wins"][0]["model"] == "cnn-seed-19"
