from dataclasses import replace

import numpy as np
import pytest

from kerneloom.contracts import ContractError, write_json
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, choose, optimize
from kerneloom.policy import quality_pass, resource_pass


def candidate():
    return {
        "name": "compressed",
        "status": "ok",
        "size_bytes": 25,
        "timing": {"p50_ms": 1.01},
        "fidelity": {"exact_outputs_match": True, "max_relative_l2": 0.4, "min_cosine": 0.9},
        "task": {
            "reference": {
                "accuracy": 0.9,
                "macro_f1": 0.9,
                "confusion_matrix": [[90, 10], [10, 90]],
            },
            "candidate": {
                "accuracy": 0.895,
                "macro_f1": 0.895,
                "confusion_matrix": [[89, 11], [10, 90]],
            },
        },
    }


def test_classification_is_explicit_not_a_silent_fidelity_relaxation():
    c = candidate()
    assert not quality_pass(c, Settings())
    assert quality_pass(c, Settings(quality_policy="classification"))
    c["fidelity"]["exact_outputs_match"] = False
    assert not quality_pass(c, Settings(quality_policy="classification"))


def test_per_class_gate_catches_hidden_minority_failure():
    c = candidate()
    c["task"]["candidate"]["confusion_matrix"] = [[80, 20], [0, 100]]
    assert not quality_pass(c, Settings(quality_policy="classification"))
    c["task"]["reference"]["confusion_matrix"] = [[100, 0], [0, 0]]
    assert not quality_pass(c, Settings(quality_policy="classification"))


def test_size_objective_respects_latency_and_minimum_gain():
    c = candidate()
    base = {"size_bytes": 100, "timing": {"p50_ms": 1}}
    s = Settings(quality_policy="classification", max_latency_ratio=1.05, min_size_reduction=0.1)
    assert choose([c], base, s) == "compressed"
    c["timing"]["p50_ms"] = 1.06
    assert choose([c], base, s) is None
    c["timing"]["p50_ms"] = 1
    c["size_bytes"] = 95
    assert not resource_pass(c, base, s)


@pytest.mark.parametrize(
    "change",
    [
        {"quality_policy": "unknown"},
        {"max_accuracy_drop": float("nan")},
        {"max_macro_f1_drop": True},
        {"max_class_recall_drop": -1},
        {"max_latency_ratio": 0},
        {"max_latency_ratio": float("inf")},
        {"min_size_reduction": 1},
        {"timing_rounds": 0},
    ],
)
def test_invalid_policy_settings(change):
    with pytest.raises(ContractError):
        replace(Settings(), **change).validate()


def test_policy_requires_validation_labels_and_records_provenance(tmp_path):
    d = create_demo(tmp_path / "fixture")
    with pytest.raises(ContractError, match="requires"):
        optimize(
            d / "model.onnx",
            d / "calibration.json",
            d / "validation.json",
            tmp_path / "missing",
            Settings(quality_policy="classification"),
        )
    import json

    from kerneloom.contracts import Dataset, inspect_model, session

    data = Dataset(d / "validation.json", inspect_model(d / "model.onnx")["inputs"])
    sess = session(d / "model.onnx")
    labels = {
        s["id"]: [int(np.argmax(sess.run(["values"], data.feed(i))[0]))]
        for i, s in enumerate(data.samples)
    }
    label_path = tmp_path / "labels.json"
    write_json(label_path, {"version": 1, "labels": labels})
    report = optimize(
        d / "model.onnx",
        d / "calibration.json",
        d / "validation.json",
        tmp_path / "run",
        Settings(
            quality_policy="classification", max_candidates=1, repeats=2, warmup=0, timing_rounds=2
        ),
        labels=label_path,
        classification_output="values",
    )
    assert report["validation_labels_sha256"]
    assert report["classification_output"] == "values"
    assert len(report["baseline"]["timing"]["rounds"]) == 2
    assert "task" in report["candidates"][0]
    assert not report["candidates"][0]["quality_pass"]  # absent validation classes cannot pass
    assert report["selected"] is None
    assert (
        json.loads((tmp_path / "run/report.json").read_text())["settings"]["quality_policy"]
        == "classification"
    )


def test_latency_objective_does_not_implicitly_impose_size_budget():
    c = candidate()
    c["size_bytes"] = 150
    c["timing"]["p50_ms"] = 0.5
    assert (
        choose(
            [c],
            {"size_bytes": 100, "timing": {"p50_ms": 1}},
            Settings(quality_policy="classification", objective="latency"),
        )
        == "compressed"
    )


def test_round_budget_detects_slow_round_hidden_by_median():
    settings = Settings(timing_rounds=3, max_latency_ratio=1.0)
    base = {"timing": {"p50_ms": 1, "rounds": [{"p50_ms": 1}] * 3}}
    c = {"timing": {"p50_ms": 0.8, "rounds": [{"p50_ms": x} for x in (0.7, 0.8, 1.1)]}}
    assert resource_pass(c, base, settings)
    strict = replace(settings, max_round_latency_ratio=1)
    assert not resource_pass(c, base, strict)
    c["timing"]["rounds"][2]["p50_ms"] = 1
    assert resource_pass(c, base, strict)
    for invalid in [True, 0, float("nan"), float("inf"), None]:
        c["timing"]["rounds"][2]["p50_ms"] = invalid
        with pytest.raises(ContractError):
            resource_pass(c, base, strict)
    c["timing"]["rounds"].pop()
    with pytest.raises(ContractError):
        resource_pass(c, base, strict)
    with pytest.raises(ContractError):
        Settings(max_round_latency_ratio=1).validate()
