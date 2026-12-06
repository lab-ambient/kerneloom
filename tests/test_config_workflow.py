import json

import pytest

from kerneloom.contracts import ContractError
from kerneloom.demo import create_demo
from kerneloom.workflow import workflow


def config(tmp_path):
    create_demo(tmp_path / "data")
    obj = {
        "version": 1,
        "model": "data/model.onnx",
        **{r: f"data/{r}.json" for r in ("calibration", "validation", "test")},
        "settings": {"warmup": 1, "repeats": 3},
    }
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(obj))
    return path, obj


def test_preflight_and_workflow(tmp_path, monkeypatch):
    path, _obj = config(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    result = workflow(path)
    assert result["status"] == "preflight_passed"
    assert result["held_out_predictions"] == "not_run"
    assert not (tmp_path / "output").exists()
    result = workflow(path, tmp_path / "output")
    assert result["held_out"] in {"passed", "failed", "not_run_no_selection"}
    report = json.loads((tmp_path / "output/run/report.json").read_text())
    assert result["selected"] == report["selected"]


def test_overlap_rejected_before_any_search(tmp_path, monkeypatch):
    path, obj = config(tmp_path)
    obj["test"] = obj["calibration"]
    path.write_text(json.dumps(obj))
    monkeypatch.setattr("kerneloom.workflow.optimize", lambda *a, **k: pytest.fail("search ran"))
    with pytest.raises(ContractError, match="calibration/test"):
        workflow(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_unknown_key_rejected(tmp_path):
    path, obj = config(tmp_path)
    obj["hidden_test_selection"] = True
    path.write_text(json.dumps(obj))
    with pytest.raises(ContractError, match="unknown"):
        workflow(path)


def test_bad_held_out_labels_refused_before_search(tmp_path, monkeypatch):
    path, obj = config(tmp_path)
    obj["settings"]["quality_policy"] = "classification"
    obj["classification_output"] = "values"
    for role in ("validation", "test"):
        samples = json.loads((tmp_path / f"data/{role}.json").read_text())["samples"]
        labels = {s["id"]: [0] for s in samples}
        if role == "test":
            labels[samples[0]["id"]] = [-1]
        (tmp_path / f"{role}-labels.json").write_text(json.dumps({"version": 1, "labels": labels}))
        obj[role + "_labels"] = f"{role}-labels.json"
    path.write_text(json.dumps(obj))
    monkeypatch.setattr("kerneloom.workflow.optimize", lambda *a, **k: pytest.fail("search ran"))
    with pytest.raises(ContractError, match="test labels"):
        workflow(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
