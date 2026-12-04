import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kerneloom.contracts import ContractError, session
from kerneloom.temporal import thin_temporal_tail


def model(root, *, length=17, stride=1, extra_output=False, axis=-1):
    rng = np.random.default_rng(9)
    weight = rng.normal(size=(4, 3, 3)).astype("f4")
    nodes = [
        helper.make_node(
            "Conv", ["signal", "w"], ["conv"], name="tail", pads=[1, 1], strides=[stride]
        ),
        helper.make_node("Relu", ["conv"], ["relu"]),
        helper.make_node("ReduceMean", ["relu", "axis"], ["values"], keepdims=0),
    ]
    output_shape = [1, 4] if axis == -1 else [1, (length + stride - 1) // stride]
    outputs = [helper.make_tensor_value_info("values", TensorProto.FLOAT, output_shape)]
    if extra_output:
        outputs.append(
            helper.make_tensor_value_info(
                "relu", TensorProto.FLOAT, [1, 4, (length + stride - 1) // stride]
            )
        )
    graph = helper.make_model(
        helper.make_graph(
            nodes,
            "pooled",
            [helper.make_tensor_value_info("signal", TensorProto.FLOAT, [1, 3, length])],
            outputs,
            [
                numpy_helper.from_array(weight, "w"),
                numpy_helper.from_array(np.array([axis], np.int64), "axis"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    path = root / "source.onnx"
    onnx.save(graph, path)
    return path, weight


@pytest.mark.parametrize("factor,stride", [(2, 1), (4, 1), (2, 2)])
def test_temporal_rewrite_evaluates_exact_retained_positions(tmp_path, factor, stride):
    source, weight = model(tmp_path, stride=stride)
    dest = tmp_path / "thin.onnx"
    evidence = thin_temporal_tail(source, dest, factor=factor)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1, 3, 17)).astype("f4")
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1)))
    activations = np.stack(
        [np.einsum("ock,bck->bo", weight, padded[:, :, i : i + 3]) for i in range(0, 17, stride)],
        axis=-1,
    )
    expected = np.maximum(activations, 0)[:, :, ::factor].mean(-1)
    actual = session(dest).run(None, {"signal": x})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert evidence["positions_after"] == activations[:, :, ::factor].shape[-1]
    assert evidence["terminal_conv_macs_after"] < evidence["terminal_conv_macs_before"]
    assert len(onnx.load(source).graph.node) == len(onnx.load(dest).graph.node)
    assert not evidence["quality_guarantee"]


@pytest.mark.parametrize("extra_output,axis", [(True, -1), (False, 1)])
def test_temporal_rewrite_rejects_dense_outputs_and_channel_pooling(tmp_path, extra_output, axis):
    source, _ = model(tmp_path, extra_output=extra_output, axis=axis)
    with pytest.raises(ContractError, match="unbranched"):
        thin_temporal_tail(source, tmp_path / "thin.onnx")


def test_temporal_rewrite_rejects_invalid_factor_and_overwrite(tmp_path):
    source, _ = model(tmp_path)
    with pytest.raises(ContractError, match="factor"):
        thin_temporal_tail(source, tmp_path / "bad.onnx", factor=True)
    existing = tmp_path / "existing.onnx"
    existing.write_bytes(b"keep")
    with pytest.raises(ContractError, match="already exists"):
        thin_temporal_tail(source, existing)
    assert existing.read_bytes() == b"keep"


def test_temporal_output_does_not_follow_dangling_symlink(tmp_path):
    source, _ = model(tmp_path)
    target = tmp_path / "not-created.onnx"
    output = tmp_path / "link.onnx"
    output.symlink_to(target)
    with pytest.raises(ContractError, match="already exists"):
        thin_temporal_tail(source, output)
    assert output.is_symlink()
    assert not target.exists()
