import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kerneloom.contracts import ContractError, session
from kerneloom.rewrites import (
    equalize_conv_channels,
    global_average_pool,
    lift_conv1d,
    pointwise_to_matmul,
)


def save(root, nodes, weights, inputs, outputs):
    model = helper.make_model(
        helper.make_graph(nodes, "rewrite-test", inputs, outputs, weights),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    path = root / "source.onnx"
    onnx.save(model, path)
    return path


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


@pytest.mark.parametrize("axis", [2, 3])
@pytest.mark.parametrize("group,stride,dilation,pads", [(1, 1, 1, [1, 1]), (2, 2, 2, [2, 1])])
def test_lift_preserves_grouped_strided_dilated_asymmetric_conv(
    tmp_path, axis, group, stride, dilation, pads
):
    rng = np.random.default_rng(1)
    w = rng.normal(size=(6, 4 // group, 3)).astype("f4")
    b = rng.normal(size=6).astype("f4")
    length = (19 + sum(pads) - dilation * 2 - 1) // stride + 1
    source = save(
        tmp_path,
        [
            helper.make_node(
                "Conv",
                ["x", "w", "b"],
                ["y"],
                group=group,
                strides=[stride],
                dilations=[dilation],
                pads=pads,
            )
        ],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
        [value("x", [2, 4, 19])],
        [value("y", [2, 6, length])],
    )
    out = tmp_path / "out.onnx"
    lift_conv1d(source, out, axis=axis)
    x = rng.normal(size=(2, 4, 19)).astype("f4")
    expected = session(source).run(None, {"x": x})[0]
    np.testing.assert_allclose(session(out).run(None, {"x": x})[0], expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("bias", [False, True])
def test_pointwise_matches_explicit_matrix_product_and_preserves_branch(tmp_path, bias):
    rng = np.random.default_rng(4)
    w = rng.normal(size=(5, 3, 1)).astype("f4")
    b = rng.normal(size=5).astype("f4")
    source = save(
        tmp_path,
        [
            helper.make_node("Conv", ["x", "w"] + (["b"] if bias else []), ["y"]),
            helper.make_node("Identity", ["x"], ["copy"]),
        ],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
        [value("x", [2, 3, 11])],
        [value("y", [2, 5, 11]), value("copy", [2, 3, 11])],
    )
    out = tmp_path / "out.onnx"
    pointwise_to_matmul(source, out)
    x = rng.normal(size=(2, 3, 11)).astype("f4")
    result, copied = session(out).run(None, {"x": x})
    expected = np.einsum("oc,bct->bot", w[:, :, 0], x) + (b[None, :, None] if bias else 0)
    np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(copied, x)


@pytest.mark.parametrize("shape,axes,keep", [([2, 3, 11], [-1], 0), ([1, 4, 3, 7], [2, 3], 1)])
def test_global_pool_covers_all_spatial_axes(tmp_path, shape, axes, keep):
    output_shape = shape[:2] + ([1] * (len(shape) - 2) if keep else [])
    source = save(
        tmp_path,
        [helper.make_node("ReduceMean", ["x", "axes"], ["y"], keepdims=keep)],
        [numpy_helper.from_array(np.array(axes, np.int64), "axes")],
        [value("x", shape)],
        [value("y", output_shape)],
    )
    out = tmp_path / "out.onnx"
    global_average_pool(source, out)
    x = np.random.default_rng(3).normal(size=shape).astype("f4")
    np.testing.assert_allclose(
        session(out).run(None, {"x": x})[0],
        x.mean(axis=tuple(axes), keepdims=bool(keep)),
        rtol=2e-5,
        atol=1e-6,
    )


def chain(root, *, branch=False, zero=False):
    rng = np.random.default_rng(9)
    w1 = (
        rng.normal(size=(4, 3, 3)).astype("f4")
        * np.array([0.001, 0.1, 10, 1000], "f4")[:, None, None]
    )
    w2 = rng.normal(size=(4, 4, 1)).astype("f4")
    if zero:
        w1[0] = 0
        w2[:, 1] = 0
    b = rng.normal(size=4).astype("f4")
    nodes = [
        helper.make_node("Conv", ["x", "w1", "b"], ["c"], name="first", pads=[1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("Conv", ["r", "w2", "b"], ["y"], name="second"),
    ]
    outputs = [value("y", [1, 4, 13])]
    if branch:
        nodes.append(helper.make_node("Identity", ["r"], ["branch"]))
        outputs.append(value("branch", [1, 4, 13]))
    return save(
        root,
        nodes,
        [
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b, "b"),
        ],
        [value("x", [1, 3, 13])],
        outputs,
    )


@pytest.mark.parametrize("zero", [False, True])
def test_equalization_preserves_logits_and_shared_bias(tmp_path, zero):
    source = chain(tmp_path, zero=zero)
    before = source.read_bytes()
    out = tmp_path / "out.onnx"
    metadata = equalize_conv_channels(source, out)
    assert len(metadata["changes"]) == 3
    x = np.random.default_rng(11).normal(size=(1, 3, 13)).astype("f4")
    np.testing.assert_allclose(
        session(out).run(None, {"x": x})[0],
        session(source).run(None, {"x": x})[0],
        rtol=3e-5,
        atol=0.003,
    )
    assert source.read_bytes() == before
    after = onnx.load(out)
    first, _, second = after.graph.node
    assert first.input[2] != second.input[2]
    assert second.input[2] == "b"


def test_equalization_rejects_branch_and_exposed_intermediate(tmp_path):
    source = chain(tmp_path, branch=True)
    with pytest.raises(ContractError, match="no supported"):
        equalize_conv_channels(source, tmp_path / "out.onnx")
    model = onnx.load(source)
    del model.graph.node[-1]
    model.graph.output[-1].name = "r"
    onnx.save(model, source)
    with pytest.raises(ContractError, match="no supported"):
        equalize_conv_channels(source, tmp_path / "out.onnx")


def test_rewrite_does_not_overwrite_or_follow_symlink(tmp_path):
    source = chain(tmp_path)
    original = source.read_bytes()
    with pytest.raises(ContractError, match="already exists"):
        lift_conv1d(source, source)
    assert source.read_bytes() == original
    link = tmp_path / "link.onnx"
    target = tmp_path / "absent.onnx"
    link.symlink_to(target)
    with pytest.raises(ContractError, match="already exists"):
        lift_conv1d(source, link)
    assert not target.exists()


def test_rewrites_reject_unsupported_options(tmp_path):
    source = chain(tmp_path)
    with pytest.raises(ContractError, match="axis"):
        lift_conv1d(source, tmp_path / "out.onnx", axis=True)
    with pytest.raises(ContractError, match="sweeps"):
        equalize_conv_channels(source, tmp_path / "out.onnx", sweeps=0)


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("axis", [2, 3])
def test_layout_corridor_preserves_outputs_and_residual_branches(tmp_path, branch, axis):
    from kerneloom.rewrites import fuse_layout_corridors

    source = chain(tmp_path, branch=branch)
    lifted = tmp_path / "lifted.onnx"
    fused = tmp_path / "fused.onnx"
    lift_conv1d(source, lifted, axis=axis)
    meta = fuse_layout_corridors(lifted, fused)
    assert any(c["kind"] == "commute_relu" for c in meta["changes"])
    assert any(c["kind"] == "bypass_inverse" for c in meta["changes"])
    x = np.random.default_rng(15).normal(size=(1, 3, 13)).astype("f4")
    for expected, actual in zip(
        session(source).run(None, {"x": x}), session(fused).run(None, {"x": x}), strict=True
    ):
        np.testing.assert_allclose(actual, expected, atol=0.003, rtol=3e-5)
    ops = [n.op_type for n in onnx.load(fused).graph.node]
    assert ops.count("Unsqueeze") == 1
    assert ops.count("Squeeze") == (2 if branch else 1)
