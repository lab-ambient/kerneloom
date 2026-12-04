"""Keep published search outcomes tied to the frozen protocol and complete raw evidence."""

import gzip
import hashlib
from pathlib import Path

import pytest

from kerneloom.contracts import read_json, sha256

ROOT = Path(__file__).resolve().parents[1] / "experiments/mixed-precision"


def task_pass(case, protocol):
    task = case["task"]
    return (
        case["fidelity"]["exact_outputs_match"]
        and task["reference"]["accuracy"] - task["candidate"]["accuracy"]
        <= protocol["max_accuracy_drop"] + 1e-12
        and task["reference"]["macro_f1"] - task["candidate"]["macro_f1"]
        <= protocol["max_macro_f1_drop"] + 1e-12
        and task["max_class_recall_drop"] is not None
        and task["max_class_recall_drop"] <= protocol["max_class_recall_drop"] + 1e-12
    )


@pytest.mark.parametrize("path", sorted(ROOT.glob("results-*.json")), ids=lambda p: p.stem)
def test_all_published_search_decisions_and_evidence_hashes(path):
    record = read_json(path)
    assert record["protocol_sha256"] == sha256(ROOT / "protocol.json")
    assert record["protocol"] == read_json(ROOT / "protocol.json")
    assert record["stress_suite"] == read_json(ROOT / "stress.json")
    assert [r["model"] for r in record["runs"]] == record["protocol"]["model_names"]
    raw = record["raw_record"]
    assert sha256(ROOT / raw["file"]) == raw["sha256"]
    digest = hashlib.sha256()
    with gzip.open(ROOT / raw["file"], "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == raw["uncompressed_sha256"]
    for run in record["runs"]:
        assert set(run["arms"]) == set(record["protocol"]["arms"])
        for arm, outcome in run["arms"].items():
            candidates = outcome["candidates"]
            assert len(candidates) == outcome["search"]["evaluated_candidates"]
            assert len(candidates) <= record["protocol"]["candidate_budget"]
            assert len({c["name"] for c in candidates}) == len(candidates)
            if outcome["selected"]:
                selected = next(c for c in candidates if c["name"] == outcome["selected"])
                assert selected["status"] == "ok"
                assert selected["quality_pass"] and selected["resource_pass"]
                assert outcome["bytes"] == selected["size_bytes"]
                assert outcome["test_timing"]["sha256"] == selected["sha256"]
                cases = [outcome["test"], *outcome["test"]["robustness"]["scenarios"]]
                assert len(cases) == 4
                assert (
                    all(task_pass(c, record["protocol"]) for c in cases)
                    == outcome["test_quality_pass"]
                )
            else:
                assert "test" not in outcome
            if arm != "beam_clean":
                for candidate in candidates:
                    if candidate["status"] == "ok":
                        cases = [candidate, *candidate["robustness"]["scenarios"]]
                        assert (
                            all(task_pass(c, record["protocol"]) for c in cases)
                            == candidate["quality_pass"]
                        )
