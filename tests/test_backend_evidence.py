"""Recompute public backend claims, including rejection of a rehashed false summary."""

import shutil
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from kerneloom.contracts import read_json, sha256, write_json

MOBILE = Path(__file__).resolve().parents[1] / "experiments/mobile"
sys.path.insert(0, str(MOBILE))
from audit_accelerator import audit_accelerator
from verify_backends import verify


@pytest.mark.parametrize("panel,wins", [("har19", 2), ("dsads-tcn7", 4)])
def test_all_backend_controls_recompute(panel, wins):
    folder = MOBILE / "results/backend-host" / panel
    assert verify(folder) == {"verified": True, "panels": 3}
    records = read_json(folder / "summary.json")["records"]
    assert len(records) == 6
    assert sum(r["comparison"]["observed_accuracy_preserving_speedup"] for r in records) == wins


def test_backend_false_summary_rejected_even_with_updated_hash(tmp_path):
    folder = tmp_path / "evidence"
    shutil.copytree(MOBILE / "results/backend-host/har19", folder)
    summary = read_json(folder / "summary.json")
    summary["records"][0]["candidate_p50_ms"] /= 10
    write_json(folder / "summary.json", summary)
    index = read_json(folder / "index.json")
    index["files"]["summary.json"] = {
        "sha256": sha256(folder / "summary.json"),
        "bytes": (folder / "summary.json").stat().st_size,
    }
    write_json(folder / "index.json", index)
    with pytest.raises(ValueError, match="published backend summary mismatch"):
        verify(folder)


def test_npu_claim_requires_original_quality_and_every_profile_offloaded():
    cpu = read_json(MOBILE / "results/lowlevel-cloud/har19/summary.json")
    summary = deepcopy(cpu)
    policy = read_json(MOBILE / "results/lowlevel-cloud/har19/audit.json")["policy"]
    for row in summary["rows"]:
        row["vendor_trace_round_median_ms"] = [
            0.05 if row["arm"] == "rewrite_corridor" else 0.1
        ] * 5
    record = {
        "backend_request": "onnx_npu",
        "bundle_sha256": cpu["bundle_sha256"],
        "complete": True,
        "smoke_only": False,
        "cases": [
            {
                "id": row["id"],
                "raw_profiles": [{"execution_detail": [{"compute_unit": "NPU"}]} for _ in range(5)],
            }
            for row in summary["rows"]
        ],
    }

    def comparison():
        return next(
            c
            for c in audit_accelerator(summary, record, cpu, policy)["comparisons"]
            if c["candidate"].endswith("--rewrite_corridor") and c["direct"].endswith("--fp32")
        )

    assert comparison()["observed_npu_only_original_quality_speedup"]
    candidate = next(c for c in record["cases"] if c["id"].endswith("--rewrite_corridor"))
    candidate["raw_profiles"][4]["execution_detail"].append({"compute_unit": "CPU"})
    assert comparison()["observed_accuracy_preserving_speedup"]
    assert not comparison()["observed_npu_only_original_quality_speedup"]
    candidate["raw_profiles"][4]["execution_detail"].pop()
    # Equal losses in both NPU arms can fool a same-backend-only quality check.
    for row in summary["rows"]:
        if row["arm"] in ("fp32", "rewrite_corridor"):
            row["test"]["accuracy"] -= 0.01
    assert comparison()["observed_accuracy_preserving_speedup"]
    assert not comparison()["observed_npu_only_original_quality_speedup"]


def test_qnn_io_ablation_rejects_extra_changes_and_quality_losses():
    from audit_qnn_io import audit_qnn_io
    from cloud import BACKENDS

    cpu = read_json(MOBILE / "results/lowlevel-cloud/har19/summary.json")
    control = deepcopy(cpu)
    tuned = deepcopy(cpu)
    tuned["rows"] = [r for r in tuned["rows"] if r["arm"] == "direct_static_qdq"]
    ident = tuned["rows"][0]["id"]
    for row in control["rows"]:
        row["vendor_trace_round_median_ms"] = [0.1] * 5
    tuned["rows"][0]["vendor_trace_round_median_ms"] = [0.05] * 5
    policy = read_json(MOBILE / "results/lowlevel-cloud/har19/audit.json")["policy"]
    records, plans = [], []
    for summary, backend in ((control, "onnx_npu"), (tuned, "onnx_npu_qnn_io")):
        records.append(
            {
                "backend_request": backend,
                "bundle_sha256": cpu["bundle_sha256"],
                "complete": True,
                "smoke_only": False,
                "device": "same-device",
                "selected_case_ids": [r["id"] for r in summary["rows"]],
                "cases": [
                    {
                        "id": row["id"],
                        "raw_profiles": [
                            {"execution_detail": [{"compute_unit": "NPU"}]} for _ in range(5)
                        ],
                    }
                    for row in summary["rows"]
                ],
            }
        )
        plans.append(
            {
                "backend": backend,
                "bundle_sha256": cpu["bundle_sha256"],
                "device": "same-device",
                "compile_options": BACKENDS[backend][0],
                "inference_options": BACKENDS[backend][1],
                "chunk_size": 10000,
                "cases": [{"id": r["id"], "tasks": ["same-tasks"]} for r in summary["rows"]],
            }
        )

    def result():
        return audit_qnn_io(control, tuned, *records, cpu, policy, plans)

    assert result()["observed_same_graph_quality_preserving_speedup"]
    assert result()["id"] == ident
    plans[1]["inference_options"] += " --extra-setting"
    with pytest.raises(ValueError, match="unexpected QNN experiment options"):
        result()
    plans[1]["inference_options"] = BACKENDS["onnx_npu_qnn_io"][1]
    plans[1]["cases"][0]["tasks"] = ["shortened-quality"]
    with pytest.raises(ValueError, match="identical frozen case"):
        result()
    plans[1]["cases"][0]["tasks"] = ["same-tasks"]
    tuned["rows"][0]["validation"]["macro_f1"] -= 0.01
    assert not result()["observed_same_graph_quality_preserving_speedup"]
