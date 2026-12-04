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
