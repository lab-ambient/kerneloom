import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from kerneloom.contracts import ContractError, Dataset, inspect_model, session, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.factorization import FactorizationProfile, factorize_matrix
from kerneloom.recipes import structural_recipes


def fixture(root, kind="Conv", shared=False):
    rng = np.random.default_rng(41)
    if kind == "Conv":
        w = (rng.normal(size=(12, 2)) @ rng.normal(size=(2, 24))).astype("f4").reshape(12, 8, 3)
        shape, output_shape = [1, 8, 19], [1, 12, 9]
        node = helper.make_node(
            "Conv", ["x", "w", "b"], ["y"], name="layer", pads=[1, 2], strides=[2], dilations=[2]
        )
        bias = rng.normal(size=12).astype("f4")
    else:
        w = (rng.normal(size=(12, 2)) @ rng.normal(size=(2, 8))).astype("f4")
        shape, output_shape = [1, 8], [1, 12]
        bias = rng.normal(size=12).astype("f4")
        node = helper.make_node(
            "Gemm", ["x", "w", "b"], ["y"], name="layer", transB=1, alpha=0.7, beta=0.2
        )
    graph = helper.make_model(
        helper.make_graph(
            [node],
            "rank-two",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
            [numpy_helper.from_array(w, "w"), numpy_helper.from_array(bias, "b")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(graph, root / "reference.onnx")
    for split in ("calibration", "validation"):
        np.savez(root / f"{split}.npz", x=rng.normal(size=(10, *shape)).astype("f4"))
        write_json(
            root / f"{split}.json",
            {
                "version": 1,
                "arrays": f"{split}.npz",
                "samples": [
                    {"id": f"{split}-{i}", "group": split, "condition": "normal"} for i in range(10)
                ],
            },
        )
    return Dataset(root / "calibration.json", inspect_model(root / "reference.onnx")["inputs"])


@pytest.mark.parametrize("kind", ["Conv", "Gemm"])
@pytest.mark.parametrize("method", ["weighted", "svd"])
def test_rank_two_rewrite_preserves_bias_padding_dilation_and_gemm_scalars(tmp_path, kind, method):
    data = fixture(tmp_path, kind)
    profile = FactorizationProfile(tmp_path / "reference.onnx", data, list(range(8)), method=method)
    evidence = profile.write(tmp_path / "factor.onnx", 0.9999)
    assert evidence["layers"][0]["rank"] == 2
    a, b = session(tmp_path / "reference.onnx"), session(tmp_path / "factor.onnx")
    assert (
        inspect_model(tmp_path / "reference.onnx")["outputs"]
        == inspect_model(tmp_path / "factor.onnx")["outputs"]
    )
    for i in range(10):
        np.testing.assert_allclose(
            a.run(None, data.feed(i))[0], b.run(None, data.feed(i))[0], atol=2e-5, rtol=1e-5
        )
    graph = onnx.load(tmp_path / "factor.onnx")
    assert "w" not in {w.name for w in graph.graph.initializer}
    assert "b" in {w.name for w in graph.graph.initializer}


def test_whitening_preserves_the_data_important_direction_at_equal_rank():
    w = np.diag([10.0, 1.0, 0.1, 0.1])
    covariance = np.diag([0.0001, 100.0, 1.0, 1.0])
    a, b, plain = factorize_matrix(w, None, 0.9)
    c, d, weighted = factorize_matrix(w, covariance, 0.9)
    assert plain["rank"] == weighted["rank"] == 1

    def loss(error):
        return np.trace(error.T @ covariance @ error)

    assert loss(w - c @ d) < loss(w - a @ b) / 100


def test_structural_optimizer_produces_real_factor_graphs_with_bounded_attempts(tmp_path):
    fixture(tmp_path)
    result = optimize(
        tmp_path / "reference.onnx",
        tmp_path / "calibration.json",
        tmp_path / "validation.json",
        tmp_path / "run",
        Settings(
            search_strategy="structural", max_candidates=8, calibration_count=8, repeats=3, warmup=1
        ),
    )
    assert len(result["candidates"]) == 8
    candidates = {c["name"]: c for c in result["candidates"]}
    assert candidates["factor_0_fp32"]["status"] == "ok"
    assert candidates["factor_0_fp32"]["quality_pass"]
    assert candidates["factor_0_int8"]["status"] == "ok"
    assert result["factorization_profile"]["calibration_ids"]
    assert (tmp_path / "run/factor_0_fp32.onnx").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"factorization_energies": []},
        {"factorization_energies": [True]},
        {"factorization_energies": [0.9, 0.9]},
        {"factorization_method": "magic"},
        {"factorization_tokens": True},
    ],
)
def test_factorization_settings_reject_invalid_contract(changes):
    with pytest.raises(ContractError):
        Settings(**changes).validate()


def test_candidate_caps_are_matched_and_common_grid_is_identical():
    direct = structural_recipes(Settings(search_strategy="ort_tuned", max_candidates=12))
    structural = structural_recipes(Settings(search_strategy="structural", max_candidates=12))
    assert len(direct) == len(structural) == 12
    assert direct[:6] == structural[:6]


@pytest.mark.parametrize("energy", [True, False, 0, -1, 1.1, float("nan"), "0.99"])
def test_invalid_energy_is_rejected(energy):
    with pytest.raises(ContractError):
        factorize_matrix(np.eye(8), None, energy)


def test_no_compression_is_explicit_and_output_is_not_overwritten(tmp_path):
    from kerneloom.factorization import factorize

    fixture(tmp_path)
    out = tmp_path / "out.onnx"
    factorize(tmp_path / "reference.onnx", tmp_path / "calibration.json", out, energy=0.999)
    before = out.read_bytes()
    with pytest.raises(ContractError, match="already exists"):
        factorize(tmp_path / "reference.onnx", tmp_path / "calibration.json", out)
    assert out.read_bytes() == before
    assert factorize_matrix(np.eye(8), None, 1.0) is None


def test_profile_failure_preserves_optimizer_report_and_common_candidates(tmp_path, monkeypatch):
    from kerneloom import engine

    fixture(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("profile unavailable")

    monkeypatch.setattr(engine, "FactorizationProfile", fail)
    result = optimize(
        tmp_path / "reference.onnx",
        tmp_path / "calibration.json",
        tmp_path / "validation.json",
        tmp_path / "run",
        Settings(search_strategy="structural", max_candidates=8, repeats=2, warmup=1),
    )
    assert len(result["candidates"]) == 8
    assert all(c["status"] == "failed" for c in result["candidates"][6:])
    assert all("profile unavailable" in c["error"] for c in result["candidates"][6:])
    assert any(c["status"] == "ok" for c in result["candidates"][:6])


def test_covariance_workspace_is_bounded(tmp_path, monkeypatch):
    import kerneloom.factorization as module

    data = fixture(tmp_path)
    monkeypatch.setattr(module, "MAX_COVARIANCE_BYTES", 1)
    with pytest.raises(ContractError, match="workspace"):
        FactorizationProfile(tmp_path / "reference.onnx", data, [0])


def test_frozen_references_have_valid_shapes_and_documented_hashes():
    from pathlib import Path

    from kerneloom.contracts import read_json, sha256

    root = Path(__file__).resolve().parents[1] / "experiments/sequence-models/checkpoints"
    for manifest in root.glob("*/manifest.json"):
        record = read_json(manifest)
        assert len(record["models"]) == 6
        assert sha256(manifest.parent / "normalization.npz") == record["normalization_sha256"]
        for model in record["models"]:
            graph = manifest.parent / model["name"] / "reference.onnx"
            info = inspect_model(graph)
            assert info["sha256"] == model["sha256"]
            inputs = {k: np.zeros(v["shape"], dtype=v["dtype"]) for k, v in info["inputs"].items()}
            assert all(np.isfinite(v).all() for v in session(graph).run(None, inputs))


@pytest.mark.parametrize("method", ["weighted", "svd"])
def test_batched_matmul_keeps_shared_weight_output_and_avoids_tensor_name_collisions(
    tmp_path, method
):
    rng = np.random.default_rng(19)
    weight = (rng.normal(size=(8, 2)) @ rng.normal(size=(2, 12))).astype("f4")
    graph = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["kerneloom_rank_0_out"], name="projection")],
            "batched-shared-weight",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 8])],
            [
                helper.make_tensor_value_info(
                    "kerneloom_rank_0_out", TensorProto.FLOAT, [2, 3, 12]
                ),
                helper.make_tensor_value_info("w", TensorProto.FLOAT, [8, 12]),
            ],
            [numpy_helper.from_array(weight, "w")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(graph, tmp_path / "model.onnx")
    np.savez(tmp_path / "inputs.npz", x=rng.normal(size=(6, 2, 3, 8)).astype("f4"))
    write_json(
        tmp_path / "inputs.json",
        {
            "version": 1,
            "arrays": "inputs.npz",
            "samples": [
                {"id": f"record-{i}", "group": "calibration", "condition": "normal"}
                for i in range(6)
            ],
        },
    )
    data = Dataset(tmp_path / "inputs.json", inspect_model(tmp_path / "model.onnx")["inputs"])
    profile = FactorizationProfile(tmp_path / "model.onnx", data, list(range(6)), method=method)
    evidence = profile.write(tmp_path / "factors.onnx", 0.9999)
    assert evidence["layers"][0]["rank"] == 2
    original, rewritten = session(tmp_path / "model.onnx"), session(tmp_path / "factors.onnx")
    for i in range(6):
        a, b = original.run(None, data.feed(i)), rewritten.run(None, data.feed(i))
        np.testing.assert_allclose(a[0], b[0], atol=2e-5, rtol=1e-5)
        np.testing.assert_array_equal(a[1], b[1])
    assert "w" in {w.name for w in onnx.load(tmp_path / "factors.onnx").graph.initializer}


@pytest.mark.parametrize("pads,stride,dilation", [([1, 2], 2, 2), ([100000, 100000], 1, 1)])
def test_sampled_conv_patches_match_padded_definition_without_allocating_padding(
    monkeypatch, pads, stride, dilation
):
    from kerneloom.factorization import _rows

    value = np.arange(2 * 3 * 9, dtype="f4").reshape(2, 3, 9)
    target = {
        "node": helper.make_node("Conv", ["x", "w"], ["y"]),
        "matrix": np.zeros((12, 4)),
        "attributes": {"pads": pads, "strides": [stride], "dilations": [dilation]},
    }
    length = (9 + sum(pads) - dilation * 3 - 1) // stride + 1
    starts = np.linspace(0, length - 1, min(7, length), dtype=int) * stride
    expected = []
    for batch in range(2):
        for start in starts:
            expected.append(
                [
                    value[batch, channel, start + k * dilation - pads[0]]
                    if 0 <= start + k * dilation - pads[0] < 9
                    else 0.0
                    for channel in range(3)
                    for k in range(4)
                ]
            )

    def no_pad(*args, **kwargs):
        raise AssertionError("must not allocate a padded activation")

    monkeypatch.setattr(np, "pad", no_pad)
    np.testing.assert_array_equal(_rows(value, target, 7), np.asarray(expected, dtype="f8"))


def test_conv_patch_workspace_rejected_before_gather(monkeypatch):
    from kerneloom.factorization import _rows

    target = {
        "node": helper.make_node("Conv", ["x", "w"], ["y"]),
        "matrix": np.zeros((2048, 4)),
        "attributes": {"pads": [2048, 2048]},
    }

    def no_gather(*args, **kwargs):
        raise AssertionError("workspace must be checked before allocation")

    monkeypatch.setattr(np, "take", no_gather)
    with pytest.raises(ContractError, match="patch workspace"):
        _rows(np.zeros((1024, 1, 1), dtype="f4"), target, 1024)


@pytest.mark.parametrize("int8", [False, True])
def test_per_layer_allocation_and_budget(tmp_path, int8):
    fixture(tmp_path)
    data = Dataset(
        tmp_path / "calibration.json", inspect_model(tmp_path / "reference.onnx")["inputs"]
    )
    profile = FactorizationProfile(tmp_path / "reference.onnx", data, [0, 1])
    with pytest.raises(ContractError, match="unknown layer"):
        profile.write(tmp_path / "bad.onnx", {"missing": 0.9})
    with pytest.raises(ContractError):
        profile.write(tmp_path / "bad.onnx", {"layer": float("nan")})
    evidence = profile.write(tmp_path / "one.onnx", {"layer": 0.99})
    assert len(evidence["layers"]) == 1
    result = optimize(
        tmp_path / "reference.onnx",
        tmp_path / "calibration.json",
        tmp_path / "validation.json",
        tmp_path / "run-layer",
        Settings(
            search_strategy="layerwise", layerwise_int8=int8, max_candidates=9, warmup=1, repeats=3
        ),
    )
    assert len(result["candidates"]) <= 9
    assert any(c.get("rank_assignment") and c["status"] == "ok" for c in result["candidates"])
