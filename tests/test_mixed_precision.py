import copy
import json
from dataclasses import replace

import numpy as np
import onnx
import pytest

from kerneloom.cli import main
from kerneloom.contracts import ContractError, Dataset, inspect_model, read_json, write_json
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, choose, optimize
from kerneloom.evaluation import evaluate
from kerneloom.policy import quality_pass
from kerneloom.robustness import StressedDataset, validate_suite
from kerneloom.search import recipes


@pytest.fixture
def fixture(tmp_path):
    root = create_demo(tmp_path / "data", "tcn")
    suite = {
        "version": 1,
        "seed": 31,
        "scenarios": [
            {"name": "noise", "transforms": [{"input": "signal", "kind": "noise", "amount": 0.05}]},
            {"name": "drift", "transforms": [{"input": "signal", "kind": "offset", "amount": 0.1}]},
            {
                "name": "missing",
                "transforms": [
                    {"input": "signal", "kind": "dropout", "axis": 2, "indices": [0, 1], "fill": 0},
                    {
                        "input": "present",
                        "kind": "dropout",
                        "axis": 0,
                        "indices": [0],
                        "fill": False,
                    },
                ],
            },
        ],
    }
    write_json(root / "stress.json", suite)
    return root, suite


def test_stress_reproducible_order_independent_and_non_mutating(fixture):
    root, suite = fixture
    specs = inspect_model(root / "model.onnx")["inputs"]
    validate_suite(suite, specs)
    data = Dataset(root / "validation.json", specs)
    original = data.arrays["signal"].copy()
    view = StressedDataset(data, suite["scenarios"][0], suite["seed"])
    first = view.feed(0)
    assert np.array_equal(first["signal"], view.feed(0)["signal"])
    assert not np.array_equal(first["signal"], data.feed(0)["signal"])
    assert np.array_equal(first["present"], data.feed(0)["present"])
    permuted = copy.deepcopy(data)
    permuted.samples.reverse()
    permuted.arrays = {k: a[::-1].copy() for k, a in data.arrays.items()}
    other = StressedDataset(permuted, suite["scenarios"][0], suite["seed"])
    assert np.array_equal(first["signal"], other.feed(len(data.samples) - 1)["signal"])
    missing = StressedDataset(data, suite["scenarios"][2], suite["seed"]).feed(0)
    assert not missing["present"].any()
    assert np.all(missing["signal"][:, :, :2] == 0)
    assert np.array_equal(original, data.arrays["signal"])


@pytest.mark.parametrize(
    "transform",
    [
        {"input": "unknown", "kind": "noise", "amount": 0.1},
        {"input": "present", "kind": "noise", "amount": 0.1},
        {"input": "signal", "kind": "noise", "amount": float("nan")},
        {"input": "signal", "kind": "noise", "amount": 0},
        {"input": "signal", "kind": "offset", "amount": True},
        {"input": "signal", "kind": "offset", "amount": 1, "typo": 1},
        {"input": "signal", "kind": "dropout", "axis": 2, "indices": [6], "fill": 0},
        {"input": "signal", "kind": "dropout", "axis": -1, "indices": [0], "fill": 0},
        {"input": "signal", "kind": "dropout", "axis": 2, "indices": [True], "fill": 0},
        {"input": "signal", "kind": "dropout", "axis": 2, "indices": [0, 0], "fill": 0},
        {"input": "signal", "kind": "dropout", "axis": 2, "indices": [0], "fill": 1e300},
        {"input": "present", "kind": "dropout", "axis": 0, "indices": [0], "fill": 0},
        {"input": "signal", "kind": "magic", "amount": 1},
    ],
)
def test_invalid_stress_rejected_before_candidate_work(fixture, transform):
    root, suite = fixture
    suite["scenarios"][0]["transforms"] = [transform]
    with pytest.raises(ContractError):
        validate_suite(suite, inspect_model(root / "model.onnx")["inputs"])


def test_overflow_is_explicit(fixture):
    root, suite = fixture
    data = Dataset(root / "validation.json", inspect_model(root / "model.onnx")["inputs"])
    data.arrays["signal"][:] = np.finfo(np.float32).max
    suite["scenarios"][0]["transforms"] = [{"input": "signal", "kind": "gain", "amount": 2}]
    with pytest.raises(ContractError, match="non-finite"):
        StressedDataset(data, suite["scenarios"][0], 0).feed(0)


def test_stress_failure_cannot_hide_behind_clean_pass():
    good = {"exact_outputs_match": True, "max_relative_l2": 0.01, "min_cosine": 0.999}
    candidate = {
        "name": "candidate",
        "status": "ok",
        "size_bytes": 50,
        "timing": {"p50_ms": 1},
        "fidelity": good,
        "robustness": {
            "scenarios": [{"name": "noise", "fidelity": dict(good, max_relative_l2=0.5)}]
        },
    }
    baseline = {"size_bytes": 100, "timing": {"p50_ms": 1}}
    assert not quality_pass(candidate, Settings())
    assert choose([candidate], baseline, Settings()) is None


@pytest.mark.parametrize("strategy", ["greedy", "beam", "random"])
def test_real_joint_quantization_and_heldout_suite(fixture, tmp_path, strategy):
    root, suite = fixture
    run = tmp_path / strategy
    report = optimize(
        root / "model.onnx",
        root / "calibration.json",
        root / "validation.json",
        run,
        Settings(
            search_strategy=strategy, max_candidates=10, repeats=3, warmup=1, calibration_count=8
        ),
        stress_suite=root / "stress.json",
    )
    assert len(report["candidates"]) <= 10
    joint = [
        c for c in report["candidates"] if c["status"] == "ok" and len(c["excluded_nodes"]) > 1
    ]
    assert joint, report["candidates"]
    candidate = joint[0]
    graph = onnx.load(run / f"{candidate['name']}.onnx")
    assert any(n.op_type == "QuantizeLinear" for n in graph.graph.node)
    assert all(
        any(n.name == name for n in graph.graph.node) for name in candidate["excluded_nodes"]
    )
    assert candidate["graph_operator_counts"]["QuantizeLinear"] > 0
    assert len(candidate["robustness"]["scenarios"]) == 3
    result = evaluate(
        root / "model.onnx", run / f"{candidate['name']}.onnx", root / "test.json", run
    )
    assert result["stress_suite"] == suite
    assert result["robustness"]["suite_sha256"] == candidate["robustness"]["suite_sha256"]
    assert isinstance(result["quality_pass"], bool)
    with pytest.raises(ContractError, match="overlap"):
        evaluate(
            root / "model.onnx", run / f"{candidate['name']}.onnx", root / "validation.json", run
        )
    changed = copy.deepcopy(suite)
    changed["seed"] += 1
    write_json(root / "different.json", changed)
    with pytest.raises(ContractError, match="differs"):
        evaluate(
            root / "model.onnx",
            run / f"{candidate['name']}.onnx",
            root / "test.json",
            run,
            stress_suite=root / "different.json",
        )


def fake_result(recipe, error=0.03):
    name, method, excluded, _ = recipe
    return {
        "name": name,
        "method": method,
        "excluded_nodes": excluded,
        "status": "ok",
        "size_bytes": 50 + len(excluded),
        "timing": {"p50_ms": 1},
        "fidelity": {"exact_outputs_match": True, "max_relative_l2": error, "min_cosine": 1},
    }


def test_search_adapts_to_measured_sensitive_node():
    rows = []
    settings = Settings(search_strategy="greedy", max_candidates=9, max_relative_l2=0.01)
    plan = recipes(
        ["a", "b", "c", "d"], settings, rows, {"size_bytes": 100, "timing": {"p50_ms": 1}}
    )
    for recipe in plan:
        # c is sensitive: restoring it helps, even though it is not the first node.
        rows.append(fake_result(recipe, 0.005 if "c" in recipe[2] else 0.5))
    joint = [c for c in rows if len(c["excluded_nodes"]) == 2]
    assert joint and all("c" in c["excluded_nodes"] for c in joint)
    assert len(rows) == 9


def test_random_unique_bounded_reproducible_and_search_exhaustion():
    def run(seed):
        rows = []
        for recipe in recipes(
            ["a", "b", "c"],
            Settings(search_strategy="random", seed=seed, max_candidates=32),
            rows,
            {},
        ):
            rows.append(fake_result(recipe))
        return rows

    a, b = run(5), run(5)
    assert a == b
    exclusions = [tuple(c["excluded_nodes"]) for c in a[3:]]
    assert len(exclusions) == len(set(exclusions)) == 6
    assert all(0 < len(e) < 3 for e in exclusions)


@pytest.mark.parametrize(
    "changes",
    [
        {"search_strategy": "magic"},
        {"beam_width": 0},
        {"beam_width": True},
        {"min_accuracy": 0.5},
        {"quality_policy": "classification", "min_accuracy": 1.1},
    ],
)
def test_settings_contract(changes):
    with pytest.raises(ContractError):
        Settings(**changes).validate()


def test_classification_absolute_floor():
    candidate = {
        "fidelity": {"exact_outputs_match": True},
        "task": {
            "reference": {"accuracy": 0.5, "macro_f1": 0.5, "confusion_matrix": [[1, 1], [1, 1]]},
            "candidate": {"accuracy": 0.5, "macro_f1": 0.5, "confusion_matrix": [[1, 1], [1, 1]]},
        },
    }
    config = Settings(quality_policy="classification")
    assert quality_pass(candidate, config)
    assert not quality_pass(candidate, replace(config, min_accuracy=0.8))


def test_cli_stress_end_to_end(fixture, tmp_path, capsys):
    root, _ = fixture
    config = tmp_path / "settings.json"
    write_json(config, {"search_strategy": "beam", "max_candidates": 8, "repeats": 2, "warmup": 1})
    dest = tmp_path / "cli-run"
    assert (
        main(
            [
                "optimize",
                "--model",
                str(root / "model.onnx"),
                "--calibration",
                str(root / "calibration.json"),
                "--validation",
                str(root / "validation.json"),
                "--settings",
                str(config),
                "--stress-suite",
                str(root / "stress.json"),
                "--out",
                str(dest),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] in ("selected", "no_feasible_candidate")
    report = read_json(dest / "report.json")
    assert report["search"]["strategy"] == "beam"
    assert report["stress_suite"]["seed"] == 31


def test_joint_restore_solves_two_independent_sensitive_branches(tmp_path):
    """An engineered counterexample: every single-node restore must still fail.

    Large outlier weights on a zero input component destroy small weights in two
    branches. Keeping both tiny branches FP32 can still compress the large branch.
    This verifies mechanism, not accuracy on a real sensor dataset.
    """
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(29)
    specs = [("bulk", 128), ("sensitive_a", 16), ("sensitive_b", 16)]
    inputs, targets, nodes, weights = [], [], [], []
    for name, dim in specs:
        inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, dim]))
        targets.append(helper.make_tensor_value_info(name + "_out", TensorProto.FLOAT, [1, dim]))
        weight = rng.normal(0, 0.05, (dim, dim)).astype("f4")
        if name != "bulk":
            weight[0] = 100
        weights.append(numpy_helper.from_array(weight, name + "_w"))
        nodes.append(helper.make_node("MatMul", [name, name + "_w"], [name + "_out"], name=name))
    graph = helper.make_model(
        helper.make_graph(nodes, "engineered_precision_case", inputs, targets, weights),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(graph, tmp_path / "model.onnx")
    for split in ("calibration", "validation", "test"):
        arrays = {}
        for name, dim in specs:
            arrays[name] = rng.normal(size=(24, 1, dim)).astype("f4")
            if name != "bulk":
                arrays[name][:, :, 0] = 0
        np.savez(tmp_path / f"{split}.npz", **arrays)
        write_json(
            tmp_path / f"{split}.json",
            {
                "version": 1,
                "arrays": f"{split}.npz",
                "samples": [
                    {"id": f"{split}-{i}", "group": split, "condition": "engineered"}
                    for i in range(24)
                ],
            },
        )
    report = optimize(
        tmp_path / "model.onnx",
        tmp_path / "calibration.json",
        tmp_path / "validation.json",
        tmp_path / "run",
        Settings(search_strategy="beam", max_candidates=8, repeats=3, warmup=1),
    )
    singles = [
        c for c in report["candidates"] if c["status"] == "ok" and len(c["excluded_nodes"]) <= 1
    ]
    assert singles and all(not c["quality_pass"] for c in singles)
    assert report["selected"] is not None
    winner = next(c for c in report["candidates"] if c["name"] == report["selected"])
    assert set(winner["excluded_nodes"]) == {"sensitive_a", "sensitive_b"}
    assert winner["size_bytes"] < report["baseline"]["size_bytes"] * 0.5
    heldout = evaluate(
        tmp_path / "model.onnx",
        tmp_path / "run/selected.onnx",
        tmp_path / "test.json",
        tmp_path / "run",
    )
    assert heldout["quality_pass"]


def test_new_demo_is_atomic_and_records_suite(tmp_path, capsys):
    target = tmp_path / "demo"
    assert (
        main(["demo", "--run", "--architecture", "tcn", "--mixed-precision", "--out", str(target)])
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["synthetic"]
    report = read_json(target / "run/report.json")
    assert report["settings"]["search_strategy"] == "beam"
    assert len(report["stress_suite"]["scenarios"]) == 3
    assert (target / "stress.json").is_file()
    assert main(["demo", "--mixed-precision", "--out", str(tmp_path / "invalid")]) == 2
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("fail_all", [False, True])
def test_late_stress_execution_failure_is_not_a_selectable_candidate(
    fixture, tmp_path, monkeypatch, fail_all
):
    from kerneloom.robustness import StressEvaluator

    root, _ = fixture
    original = StressEvaluator.evaluate
    calls = 0

    def fail_after_clean_inference(self, sess):
        nonlocal calls
        calls += 1
        if calls > 1 and (fail_all or calls == 2):
            raise ContractError("non-finite stressed candidate output")
        return original(self, sess)

    monkeypatch.setattr(StressEvaluator, "evaluate", fail_after_clean_inference)
    output = tmp_path / "late-failure"
    report = optimize(
        root / "model.onnx",
        root / "calibration.json",
        root / "validation.json",
        output,
        Settings(search_strategy="beam", max_candidates=8, repeats=2, warmup=1),
        stress_suite=root / "stress.json",
    )
    assert len(report["candidates"]) == 8
    first = report["candidates"][0]
    assert first["status"] == "failed"
    assert not first["quality_pass"]
    assert not (output / (first["name"] + ".onnx")).exists()
    assert "stressed candidate" in first["error"]
    if fail_all:
        assert report["selected"] is None
        assert not (output / "selected.onnx").exists()
        assert all(c["status"] == "failed" for c in report["candidates"])
    else:
        assert any(c["status"] == "ok" for c in report["candidates"][1:])
        assert report["selected"] != first["name"]


def test_enormous_numeric_settings_and_stress_amounts_are_contract_errors(fixture):
    for field in ("max_latency_ratio", "min_accuracy", "max_relative_l2"):
        with pytest.raises(ContractError):
            Settings(**{field: 10**400}).validate()
    root, suite = fixture
    suite["scenarios"][0]["transforms"][0]["amount"] = 10**400
    with pytest.raises(ContractError):
        validate_suite(suite, inspect_model(root / "model.onnx")["inputs"])
