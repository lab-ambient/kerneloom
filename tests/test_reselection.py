import json

import pytest

from kerneloom.contracts import ContractError
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, choose, optimize
from kerneloom.evaluation import evaluate
from kerneloom.reselection import reselect


def test_reselection_integrity_refusal_and_holdout(tmp_path):
    data = create_demo(tmp_path / "data")
    run = tmp_path / "run"
    original = optimize(
        data / "model.onnx",
        data / "calibration.json",
        data / "validation.json",
        run,
        Settings(repeats=2, warmup=0, max_candidates=2),
    )
    snapshots = (run / "report.json").read_bytes()
    settings = Settings(**{**original["settings"], "min_size_reduction": 0.99})
    refused = reselect(run, tmp_path / "refused", {"min_size_reduction": 0.99})
    assert refused["selected"] == choose(original["candidates"], original["baseline"], settings)
    assert refused["selected"] is None
    assert not (tmp_path / "refused/selected.onnx").exists()
    result = reselect(run, tmp_path / "same", {})
    assert result["selected"] == original["selected"]
    assert (run / "report.json").read_bytes() == snapshots
    assert result["reselection"]["candidate_builds"] == 0
    assert "Reused measurements" in (tmp_path / "same/report.html").read_text()
    if result["selected"]:
        assert evaluate(
            data / "model.onnx",
            tmp_path / "same/selected.onnx",
            data / "test.json",
            tmp_path / "same",
        )["quality_pass"]
        with pytest.raises(ContractError, match="overlap"):
            evaluate(
                data / "model.onnx",
                tmp_path / "same/selected.onnx",
                data / "validation.json",
                tmp_path / "same",
            )
    with pytest.raises(ContractError):
        reselect(run, tmp_path / "invalid", {"quality_policy": "classification"})
    candidate = next(c for c in original["candidates"] if c["status"] == "ok")
    (run / (candidate["name"] + ".onnx")).write_bytes(b"corrupt")
    with pytest.raises(ContractError, match="bytes"):
        reselect(run, tmp_path / "corrupt", {})
    original["candidates"][0]["name"] = "../outside"
    (run / "report.json").write_text(json.dumps(original))
    with pytest.raises(ContractError):
        reselect(run, tmp_path / "traversal", {})


def test_round_guard_reuses_all_rounds(tmp_path):
    data = create_demo(tmp_path / "data")
    run = tmp_path / "run"
    optimize(
        data / "model.onnx",
        data / "calibration.json",
        data / "validation.json",
        run,
        Settings(repeats=2, warmup=0, max_candidates=2, timing_rounds=3),
    )
    target = tmp_path / "strict"
    replay = reselect(run, target, {"max_round_latency_ratio": 1e-12})
    assert replay["selected"] is None
    assert not (target / "selected.onnx").exists()
    assert " / 1e-12" in (target / "report.html").read_text()
