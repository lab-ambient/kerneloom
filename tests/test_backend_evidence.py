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


@pytest.mark.parametrize(
    "kind,panel,wins",
    [
        ("backend-host", "har19", 2),
        ("backend-host", "dsads-tcn7", 4),
        ("backend-host-repeat", "har19", 0),
        ("backend-host-repeat", "dsads-tcn7", 4),
    ],
)
def test_all_backend_controls_recompute(kind, panel, wins):
    folder = MOBILE / "results" / kind / panel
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
    assert not result()["cpu_boundary_eliminated_all_profiles"]
    baseline_raw = next(c for c in records[0]["cases"] if c["id"] == ident)
    for profile in baseline_raw["raw_profiles"]:
        profile["execution_detail"].append({"compute_unit": "CPU"})
    assert result()["cpu_boundary_eliminated_all_profiles"]
    records[1]["cases"][0]["raw_profiles"][4]["execution_detail"].append({"compute_unit": "CPU"})
    assert not result()["cpu_boundary_eliminated_all_profiles"]
    assert result()["observed_same_graph_quality_preserving_speedup"]
    records[1]["cases"][0]["raw_profiles"][4]["execution_detail"].pop()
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
    baseline_row = next(r for r in control["rows"] if r["id"] == ident)
    baseline_row["validation"]["macro_f1"] -= 0.01
    assert all(result()["quality_vs_control"].values())
    assert not result()["observed_same_graph_quality_preserving_speedup"]


@pytest.mark.parametrize(
    "kind,panel,cases,jobs",
    [
        ("lowlevel-npu", "har19", 5, 40),
        ("lowlevel-npu", "dsads-tcn7", 5, 40),
        ("qnn-io", "har19", 1, 8),
        ("qnn-io", "dsads-tcn7", 1, 8),
    ],
)
def test_real_accelerator_archive_is_complete_and_recomputes(kind, panel, cases, jobs):
    from recompute import verify as verify_cloud

    folder = MOBILE / "results" / kind / panel
    assert verify_cloud(folder) == {"verified": True, "complete": True, "cases": cases}
    assert read_json(folder / "index.json")["job_statuses"] == {"done": jobs}
    rows = read_json(folder / "summary.json")["rows"]
    assert len(rows) == cases and all(row["status"] == "ok" for row in rows)
    assert all(len(row["vendor_trace_round_median_ms"]) == 5 for row in rows)


def test_qnn_io_rehashed_false_placement_claim_is_rejected(tmp_path):
    from recompute import verify as verify_cloud

    folder = tmp_path / "evidence"
    shutil.copytree(MOBILE / "results/qnn-io/har19", folder)
    audit_file = folder / "qnn-io-audit.json"
    value = read_json(audit_file)
    value["cpu_boundary_eliminated_all_profiles"] = not value[
        "cpu_boundary_eliminated_all_profiles"
    ]
    write_json(audit_file, value)
    index = read_json(folder / "index.json")
    index["files"][audit_file.name] = {
        "sha256": sha256(audit_file),
        "bytes": audit_file.stat().st_size,
    }
    write_json(folder / "index.json", index)
    with pytest.raises(ValueError, match="QNN I/O audit differs from retained evidence"):
        verify_cloud(folder)
