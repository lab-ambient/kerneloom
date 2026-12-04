"""Frozen selections must survive packaging without test-driven replacement."""

import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/mobile"))
from common import digest, load_bundle, write
from refine_bundle import build


def fixture(tmp_path, family):
    source, search = tmp_path / "source", tmp_path / "search"
    (source / "cnn-seed-7").mkdir(parents=True)
    search.mkdir()
    ref = source / "cnn-seed-7/reference.onnx"
    graph = helper.make_model(
        helper.make_graph(
            [helper.make_node("ReduceMean", ["signal", "axes"], ["scores"], keepdims=0)],
            "fixture",
            [helper.make_tensor_value_info("signal", TensorProto.FLOAT, [1, 3, 4])],
            [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3])],
            [numpy_helper.from_array(np.array([2], np.int64), "axes")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(graph, ref)
    ids = {}
    rng = np.random.default_rng(1)
    for split in ["calibration", "validation", "test"]:
        data = rng.normal(size=(3, 1, 3, 4)).astype("f4")
        np.savez(source / (split + ".npz"), signal=data)
        samples = [{"id": f"{split}-{i}", "group": split, "condition": "clean"} for i in range(3)]
        ids[split] = [s["id"] for s in samples]
        write(
            source / (split + ".json"), {"version": 1, "arrays": split + ".npz", "samples": samples}
        )
        write(
            source / (split + "-labels.json"),
            {
                "version": 1,
                "labels": {
                    s["id"]: [int(data[i].mean(-1).argmax())] for i, s in enumerate(samples)
                },
            },
        )
    prefix = "direct" if family == "rewrite" else "factor-1"
    candidate = "proposal"
    rows = []
    for ident, recipe in [
        (prefix + "-fp32", "fp32"),
        (prefix + "-dynamic_int8", "dynamic_int8"),
        (prefix + "-qdq_u8s8_conv", "qdq_u8s8_conv"),
        (candidate, "fp32"),
    ]:
        p = search / (ident + ".onnx")
        shutil.copyfile(ref, p)
        rows.append(
            {
                "id": ident,
                "recipe": recipe,
                "factor": 1,
                "status": "ok",
                "model": p.name,
                "sha256": digest(p),
                "quality_vs_fp32": True,
                "quality_vs_selected_direct": True,
            }
        )
    selected = "selected_rewrite" if family == "rewrite" else "selected_temporal"
    report = {
        "dataset": "uci-har",
        "selection_frozen": True,
        "test_outputs_accessed": False,
        "protocol": {
            "quality": {
                "min_accuracy": 0.75,
                "max_accuracy_drop": 0,
                "max_macro_f1_drop": 0,
                "max_class_recall_drop": 0.05,
            }
        },
        "models": [
            {
                "name": "cnn-seed-7",
                selected: candidate,
                "selected_direct": prefix + "-fp32",
                "reference_sha256": digest(ref),
                "validation_ids": ids["validation"],
                "calibration_ids": ids["calibration"],
                "candidates": rows,
            }
        ],
    }
    write(search / "validation-search.json", report)
    return source, search, report


@pytest.mark.parametrize("family", ["temporal", "rewrite"])
def test_package_preserves_frozen_hashes_and_controls(tmp_path, family):
    source, search, report = fixture(tmp_path, family)
    output = tmp_path / "bundle"
    result = build(source, search, "cnn-seed-7", output, family=family)
    verified = load_bundle(output)
    assert len(verified["cases"]) == 4
    assert result["selection_sha256"] == digest(search / "validation-search.json")
    proposed = next(c for c in result["cases"] if c["family"] == family)
    assert proposed["validation_search_candidate"] == "proposal"
    assert proposed["sha256"] == report["models"][0]["candidates"][-1]["sha256"]
    assert {c["arm"] for c in result["cases"]} == {
        "fp32",
        "direct_dynamic_int8",
        "direct_static_qdq",
        family + "_candidate",
    }


@pytest.mark.parametrize(
    "failure", ["not_frozen", "test_accessed", "quality_failed", "model_tampered", "split_changed"]
)
def test_package_rejects_untrusted_selection_before_publication(tmp_path, failure):
    source, search, report = fixture(tmp_path, "rewrite")
    if failure == "not_frozen":
        report["selection_frozen"] = False
    if failure == "test_accessed":
        report["test_outputs_accessed"] = True
    if failure == "quality_failed":
        report["models"][0]["candidates"][-1]["quality_vs_selected_direct"] = False
    if failure == "model_tampered":
        (search / "proposal.onnx").write_bytes(b"tampered")
    if failure == "split_changed":
        report["models"][0]["validation_ids"][0] = "wrong"
    write(search / "validation-search.json", report)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError):
        build(source, search, "cnn-seed-7", output, family="rewrite")
    assert not output.exists()
