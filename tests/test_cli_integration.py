"""Real ONNX executions through public CLI, with deterministic task expectations."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kerneloom.cli import main
from kerneloom.contracts import write_json


@pytest.fixture
def scores_fixture(tmp_path):
    inputs = [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])]
    outputs = [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [2, 3])]
    for filename, nodes, initializers in [
        ("reference.onnx", [helper.make_node("Identity", ["input"], ["scores"])], []),
        (
            "candidate.onnx",
            [helper.make_node("Add", ["input", "bias"], ["scores"])],
            [numpy_helper.from_array(np.array([5.0, 0.0, 0.0], dtype="f4"), "bias")],
        ),
    ]:
        model = helper.make_model(
            helper.make_graph(nodes, "scores", inputs, outputs, initializers),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.save(model, tmp_path / filename)
    np.savez(
        tmp_path / "inputs.npz",
        input=np.array(
            [
                [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
                [[0.0, 0.0, 4.0], [0.0, 4.0, 0.0]],
            ],
            dtype="f4",
        ),
    )
    write_json(
        tmp_path / "data.json",
        {
            "version": 1,
            "arrays": "inputs.npz",
            "samples": [
                {"id": "a", "group": "a", "condition": "walk"},
                {"id": "b", "group": "b", "condition": "rest"},
            ],
        },
    )
    write_json(tmp_path / "labels.json", {"version": 1, "labels": {"a": [0, 1], "b": [2, 1]}})
    return tmp_path


def evaluate_args(root):
    return [
        "evaluate",
        "--reference",
        str(root / "reference.onnx"),
        "--model",
        str(root / "candidate.onnx"),
        "--data",
        str(root / "data.json"),
    ]


def test_cli_labeled_evaluation_actual_inference(scores_fixture, capsys):
    root = scores_fixture
    assert (
        main(
            [
                *evaluate_args(root),
                "--labels",
                str(root / "labels.json"),
                "--classification-output",
                "scores",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    task = report["task"]
    assert task["reference"]["accuracy"] == 1.0
    assert task["candidate"]["accuracy"] == 0.25
    assert task["candidate"]["confusion_matrix"] == [[1, 0, 0], [2, 0, 0], [1, 0, 0]]
    assert task["accuracy_delta"] == -0.75
    assert task["reference"]["macro_f1"] == 1.0
    assert task["candidate"]["macro_f1"] == pytest.approx(2 / 15)
    assert task["by_condition"]["rest"]["candidate"]["accuracy"] == 0
    assert report["fidelity"]["max_relative_l2"] > 0
    assert "classification" in report["scope"]


def test_backend_confirmation_rejects_real_task_loss_and_retains_evidence(scores_fixture, capsys):
    from kerneloom.contracts import sha256

    root = scores_fixture
    out = root / "backend"
    assert (
        main(
            [
                "benchmark-backends",
                "--reference",
                str(root / "reference.onnx"),
                "--model",
                str(root / "candidate.onnx"),
                "--data",
                str(root / "data.json"),
                "--labels",
                str(root / "labels.json"),
                "--classification-output",
                "scores",
                "--out",
                str(out),
                "--rounds",
                "3",
                "--warmup",
                "1",
                "--repeats",
                "10",
            ]
        )
        == 0
    )
    capsys.readouterr()
    report = json.loads((out / "report.json").read_text())
    assert report["complete"]
    panel = report["panels"][0]
    assert panel["status"] == "ok"
    for mode in ("host", "bound"):
        comparison = panel["comparisons"][mode]
        assert not comparison["observed_zero_task_loss"]
        assert not comparison["observed_accuracy_preserving_speedup"]
        assert comparison["task_vs_same_backend_direct"]["candidate"]["accuracy"] == 0.25
        for arm in ("direct", "candidate"):
            record = panel["arms"][arm]
            assert record["placement"]["verified"]
            assert len(record["timing"][mode]["rounds"]) == 3
            archive = record["quality"][mode]["outputs"]
            assert sha256(out / archive["file"]) == archive["sha256"]
            with np.load(out / archive["file"]) as arrays:
                assert arrays["scores"].shape == (2, 2, 3)


def test_backend_unavailable_is_a_recorded_failure_and_nonzero_exit(
    scores_fixture, capsys, monkeypatch
):
    from kerneloom import backends

    monkeypatch.setattr(backends.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    root = scores_fixture
    write_json(root / "gpu.json", [{"backend": "cuda_graph"}])
    assert (
        main(
            [
                "benchmark-backends",
                "--reference",
                str(root / "reference.onnx"),
                "--model",
                str(root / "candidate.onnx"),
                "--data",
                str(root / "data.json"),
                "--configs",
                str(root / "gpu.json"),
                "--out",
                str(root / "failed"),
                "--rounds",
                "3",
                "--warmup",
                "1",
                "--repeats",
                "10",
            ]
        )
        == 1
    )
    capsys.readouterr()
    report = json.loads((root / "failed/report.json").read_text())
    assert report["complete"]
    panel = report["panels"][0]
    assert panel["status"] == "failed"
    assert panel["comparisons"] == {}
    assert all("unavailable" in r["error"] for r in panel["arms"].values())


@pytest.mark.parametrize("argument", ["--labels", "--classification-output"])
def test_cli_task_arguments_must_be_paired(scores_fixture, capsys, argument):
    value = str(scores_fixture / "labels.json") if argument == "--labels" else "scores"
    assert main([*evaluate_args(scores_fixture), argument, value]) == 2
    assert "provide both" in capsys.readouterr().err


def test_cli_compatibility_executes_only_when_data_provided(scores_fixture, capsys):
    model = str(scores_fixture / "reference.onnx")
    assert main(["compatibility", model]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["runtime_load"] == "passed"
    assert result["execution"]["status"] == "not_run"
    assert main(["compatibility", model, "--data", str(scores_fixture / "data.json")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["execution"]["status"] == "passed"
    assert result["execution"]["samples"] == 2
    assert all(not recipe["target_nodes"] for recipe in result["recipes"].values())


def test_cli_compatibility_rejects_invalid_inputs(scores_fixture, capsys):
    assert main(["compatibility", str(scores_fixture / "missing.onnx")]) == 2
    assert "model missing" in capsys.readouterr().err
    model = scores_fixture / "reference.onnx"
    assert main(["compatibility", str(model), "--data", str(scores_fixture / "missing.json")]) == 2
    assert "kerneloom:" in capsys.readouterr().err
    graph = onnx.load(model)
    graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    onnx.save(graph, model)
    assert main(["compatibility", str(model)]) == 2
    assert "requires bounded, fixed" in capsys.readouterr().err
