"""Real CPU-bound execution plus fail-closed accelerator policy checks (not GPU benchmarks)."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from kerneloom.backends import BackendConfig, BackendRunner, placement_audit
from kerneloom.contracts import ContractError


@pytest.fixture
def model(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "bias"], ["y"])],
        "multi-input",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 4]) for n in ("x", "bias")],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path
    )
    return path


def test_bound_runner_updates_every_input_and_does_not_alias_old_output(model, tmp_path):
    runner = BackendRunner(model, BackendConfig(), tmp_path / "profile")
    feed = {"x": np.arange(4, dtype="f4")[None], "bias": np.ones((1, 4), dtype="f4")}
    first = runner.run(feed)["y"]
    audit = runner.finish_profile()
    assert audit["verified"]
    assert audit["kernel_event_counts"]["CPUExecutionProvider"] >= 1
    addresses = [v.data_ptr() for v in runner.buffers["inputs"].values()]
    second_feed = {"x": feed["x"] + 7, "bias": feed["bias"] * -2}
    for mode in ("host", "bound"):
        np.testing.assert_array_equal(runner.run(second_feed, mode)["y"], feed["x"] + 5)
        assert runner.time_call(second_feed, mode) > 0
    np.testing.assert_array_equal(first, feed["x"] + 1)
    assert addresses == [v.data_ptr() for v in runner.buffers["inputs"].values()]


def test_runner_rejects_changed_shapes_nonfinite_and_concurrent_use(model):
    runner = BackendRunner(model, BackendConfig())
    feed = {n: np.ones((1, 4), dtype="f4") for n in ("x", "bias")}
    for bad in (
        {"x": feed["x"]},
        {**feed, "x": np.ones((2, 4), dtype="f4")},
        {**feed, "x": np.full((1, 4), np.nan, dtype="f4")},
    ):
        with pytest.raises(ContractError):
            runner.run(bad)
    with pytest.raises(ContractError, match="mode"):
        runner.time_call(feed, "resident-ish")
    with runner._lock:
        with pytest.raises(ContractError, match="single-caller"):
            runner.run(feed)
        with pytest.raises(ContractError, match="single-caller"):
            runner.time_call(feed, "bound")


def test_unavailable_provider_never_initializes_cpu(model, monkeypatch):
    import kerneloom.backends as module

    monkeypatch.setattr(module.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ContractError, match="unavailable"):
        BackendRunner(model, BackendConfig(backend="cuda_graph"))


def test_provider_load_fallback_is_rejected(model, monkeypatch):
    import kerneloom.backends as module

    class Fallback:
        def __init__(self, *args, **kwargs):
            pass

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(module.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(module.ort, "InferenceSession", Fallback)
    with pytest.raises(ContractError, match="initialized a fallback"):
        BackendRunner(model, BackendConfig(backend="cuda"))


def test_actual_node_placement_required_and_cpu_partition_rejected():
    def event(provider):
        return {"cat": "Node", "args": {"provider": provider}}

    cfg = BackendConfig(backend="tensorrt")
    assert not placement_audit([], cfg)["verified"]
    assert not placement_audit([event("CUDAExecutionProvider")], cfg)["verified"]
    assert placement_audit(
        [event("TensorrtExecutionProvider"), event("CUDAExecutionProvider")], cfg
    )["verified"]
    audit = placement_audit(
        [event("TensorrtExecutionProvider"), event("CPUExecutionProvider")], cfg
    )
    assert not audit["verified"]
    assert audit["unexpected_providers"] == ["CPUExecutionProvider"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threads": True},
        {"threads": 0},
        {"device_id": -1},
        {"workspace_bytes": 0},
        {"cuda_tf32": True},
        {"tensorrt_fp16": True},
        {"backend": "magic"},
        {"backend": "qnn_htp"},
        {"backend": "cuda", "cuda_tf32": "false"},
    ],
)
def test_backend_options_are_strict(kwargs):
    with pytest.raises(ContractError):
        BackendConfig(**kwargs).validate()


def test_cuda_graph_and_direct_use_explicit_precision_and_padding_controls():
    direct = BackendConfig(backend="cuda", cuda_conv1d_pad_to_nc1d=True).providers()
    graph = BackendConfig(backend="cuda_graph", cuda_conv1d_pad_to_nc1d=True).providers()
    assert direct[0][1]["use_tf32"] == "0"
    assert direct[0][1]["cudnn_conv1d_pad_to_nc1d"] == "1"
    assert graph[0][1] == {**direct[0][1], "enable_cuda_graph": "1"}


def test_qnn_library_cannot_silently_change_requested_accelerator(tmp_path):
    gpu = tmp_path / "libQnnGpu.so"
    gpu.write_bytes(b"fixture-name-check-only")
    with pytest.raises(ContractError, match="does not match"):
        BackendConfig(backend="qnn_htp", qnn_backend_path=str(gpu)).validate()
    BackendConfig(backend="qnn_gpu", qnn_backend_path=str(gpu)).validate()


def test_equal_aggregate_quality_cannot_hide_condition_regression(tmp_path):
    from kerneloom.backend_benchmark import no_task_loss
    from kerneloom.contracts import write_json
    from kerneloom.tasks import classification

    samples = [{"id": "a", "condition": "test"}, {"id": "b", "condition": "validation"}]
    write_json(tmp_path / "labels.json", {"version": 1, "labels": {"a": [0], "b": [0]}})
    right = {"y": np.array([[1, 0]], dtype="f4")}
    wrong = {"y": np.array([[0, 1]], dtype="f4")}
    task = classification([right, wrong], [wrong, right], samples, tmp_path / "labels.json", "y")
    assert task["accuracy_delta"] == task["macro_f1_delta"] == 0
    assert not no_task_loss(task)


def test_qnn_avoids_implicit_half_precision_and_cpu_io_offload(tmp_path):
    htp = tmp_path / "libQnnHtp.so"
    htp.write_bytes(b"fixture-policy-only")
    config = BackendConfig(backend="qnn_htp", qnn_backend_path=str(htp))
    options = config.providers()[0][1]
    assert options["enable_htp_fp16_precision"] == "0"
    assert options["offload_graph_io_quantization"] == "0"
    tuned = BackendConfig(
        backend="qnn_htp",
        qnn_backend_path=str(htp),
        qnn_htp_fp16=True,
        qnn_graph_optimization_level=3,
        qnn_performance_mode="burst",
    )
    assert tuned.providers()[0][1]["enable_htp_fp16_precision"] == "1"
    assert tuned.providers()[0][1]["htp_graph_finalization_optimization_mode"] == "3"
    with pytest.raises(ContractError, match="HTP tuning"):
        BackendConfig(qnn_htp_fp16=True).validate()
    with pytest.raises(ContractError, match="integer 0..3"):
        BackendConfig(qnn_graph_optimization_level=True).validate()
