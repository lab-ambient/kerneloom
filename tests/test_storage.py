import numpy as np
import onnx
import pytest
from onnx import numpy_helper

from kerneloom.contracts import ContractError, session
from kerneloom.demo import create_demo
from kerneloom.storage import fp16_weight_storage


def test_storage_preserves_fp32_binding_and_reduces_file(tmp_path):
    fixture = create_demo(tmp_path / "fixture")
    source = fixture / "model.onnx"
    target = tmp_path / "packed.onnx"
    assert fp16_weight_storage(source, target) == 2
    assert target.stat().st_size < source.stat().st_size * 0.6
    data = np.load(fixture / "test.npz")
    feed = {k: v[0] for k, v in data.items()}
    reference = session(source).run(None, feed)
    actual = session(target).run(None, feed)
    assert actual[0].dtype == np.float32
    np.testing.assert_allclose(reference[0], actual[0], atol=0.002, rtol=0.01)
    np.testing.assert_array_equal(reference[1], actual[1])


def test_unrepresentable_weights_fail_without_silent_clipping(tmp_path):
    fixture = create_demo(tmp_path / "fixture")
    source = fixture / "model.onnx"
    model = onnx.load(source)
    tensor = next(t for t in model.graph.initializer if numpy_helper.to_array(t).size > 256)
    tensor.CopyFrom(
        numpy_helper.from_array(
            np.full(numpy_helper.to_array(tensor).shape, 1e10, np.float32), tensor.name
        )
    )
    onnx.save(model, source)
    with pytest.raises(ContractError, match="range"):
        fp16_weight_storage(source, tmp_path / "packed.onnx")


def test_storage_candidate_integrates_with_unchanged_fidelity_policy(tmp_path):
    from kerneloom.engine import Settings, optimize

    d = create_demo(tmp_path / "demo")
    report = optimize(
        d / "model.onnx",
        d / "calibration.json",
        d / "validation.json",
        tmp_path / "run",
        Settings(include_fp16_storage=True, max_candidates=7, repeats=3, warmup=1),
    )
    c = next(c for c in report["candidates"] if c["name"] == "fp16_storage")
    assert c["status"] == "ok" and c["quality_pass"]
    assert c["stored_weight_tensors"] == 2
    assert c["size_bytes"] < report["baseline"]["size_bytes"] * 0.6
    assert "FP32" in c["compute_precision"]
