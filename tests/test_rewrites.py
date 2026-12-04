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


def test_algebraic_strategy_runs_with_direct_controls_and_keeps_failures(tmp_path):
    from kerneloom.demo import create_demo
    from kerneloom.engine import Settings, optimize
    from kerneloom.evaluation import evaluate

    fixture = create_demo(tmp_path / "fixture", "conv")
    out = tmp_path / "run"
    result = optimize(
        fixture / "model.onnx",
        fixture / "calibration.json",
        fixture / "validation.json",
        out,
        Settings(
            search_strategy="algebraic",
            objective="latency",
            max_candidates=7,
            repeats=3,
            warmup=1,
            timing_rounds=2,
            calibration_count=4,
            max_relative_l2=1e-5,
            min_cosine=0.99999,
        ),
    )
    assert len(result["candidates"]) == 7
    assert [c["name"] for c in result["candidates"][:3]] == [
        "dynamic_int8",
        "ort_s8_minmax",
        "ort_u8_minmax",
    ]
    for name in ["rewrite_layout_h", "rewrite_layout_w", "rewrite_lift_h"]:
        row = next(c for c in result["candidates"] if c["name"] == name)
        assert row["status"] == "ok"
        assert row["quality_pass"]
        assert row["calibration_ids"] == []
        assert row["rewrite"]["stages"]
    failed = next(c for c in result["candidates"] if c["name"] == "rewrite_equalized_layout_h")
    assert failed["status"] == "failed"  # only one convolution, so no equalizable pair
    assert "no supported" in failed["error"]
    assert not list(out.glob(".kerneloom-rewrite-*"))
    chosen = out / "rewrite_layout_h.onnx"
    assessment = evaluate(fixture / "model.onnx", chosen, fixture / "test.json", out)
    assert assessment["quality_pass"]


def test_algebraic_budget_contains_complete_direct_grid():
    from kerneloom.engine import Settings
    from kerneloom.recipes import COMMON, EXTRA_ORT
    from kerneloom.search import recipes

    settings = Settings(search_strategy="algebraic", max_candidates=19)
    settings.validate()
    planned = list(recipes([], settings, [], {}))
    assert len(planned) == 19
    assert len({r[0] for r in planned}) == 19
    assert {r[0] for r in [*COMMON, *EXTRA_ORT]} <= {r[0] for r in planned}


def test_rewrite_publication_is_atomic_on_failed_write(tmp_path, monkeypatch):
    from pathlib import Path

    source = chain(tmp_path)
    original_write = Path.write_bytes

    def interrupted_write(path, data):
        if path.parent.name.startswith(".kerneloom-graph-"):
            original_write(path, data[:10])
            raise OSError("simulated interrupted write")
        return original_write(path, data)

    monkeypatch.setattr(Path, "write_bytes", interrupted_write)
    out = tmp_path / "candidate.onnx"
    with pytest.raises(OSError, match="interrupted"):
        lift_conv1d(source, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".kerneloom-graph-*"))


def test_rewrite_checks_staged_bindings_before_publication(tmp_path, monkeypatch):
    from pathlib import Path

    import kerneloom.rewrites as module

    source = chain(tmp_path)
    inspect = module.inspect_model

    def changed_binding(path):
        info = inspect(path)
        if Path(path).parent.name.startswith(".kerneloom-graph-"):
            info["outputs"] = {"unexpected": {"shape": [1, 1], "dtype": "float32"}}
        return info

    monkeypatch.setattr(module, "inspect_model", changed_binding)
    out = tmp_path / "candidate.onnx"
    with pytest.raises(ContractError, match="external bindings"):
        lift_conv1d(source, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".kerneloom-graph-*"))
