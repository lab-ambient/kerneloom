"""Separate offload evidence, original-CPU quality and same-backend speed comparisons."""

from collections import Counter

from audit_temporal import audit
from common import quality


def audit_accelerator(summary, record, cpu_summary, policy):
    if policy["max_accuracy_drop"] != 0 or policy["max_macro_f1_drop"] != 0:
        raise ValueError("accelerator confirmation requires zero observed accuracy/macro-F1 loss")
    if record.get("backend_request") not in ("onnx_npu", "onnx_npu_qnn_io", "qnn_npu"):
        raise ValueError("requires an explicit NPU request")
    if not (summary["bundle_sha256"] == record["bundle_sha256"] == cpu_summary["bundle_sha256"]):
        raise ValueError("accelerator and CPU source bundles differ")
    if not record["complete"] or record["smoke_only"]:
        raise ValueError("requires complete full-data collector records")
    if (
        not summary["complete"]
        or not cpu_summary["complete"]
        or summary["smoke_only"]
        or cpu_summary["smoke_only"]
    ):
        raise ValueError("requires complete full-data confirmations")
    cpu = {r["id"]: r for r in cpu_summary["rows"]}
    source_fp32 = {r["model"]: r for r in cpu_summary["rows"] if r["arm"] == "fp32"}
    raw = {r["id"]: r for r in record["cases"]}
    rows = []
    for row in summary["rows"]:
        item = {"id": row["id"], "arm": row["arm"], "status": row["status"]}
        rows.append(item)
        if row["status"] != "ok":
            continue
        profiles = raw[row["id"]]["raw_profiles"]
        counts = [
            dict(
                Counter(
                    str(op.get("compute_unit", "UNKNOWN")).upper()
                    for op in p.get("execution_detail", [])
                )
            )
            for p in profiles
        ]
        reference = source_fp32[row["model"]]
        item.update(
            profile_operator_counts=counts,
            npu_observed_every_profile=len(counts) == 5
            and all(c.get("NPU", 0) > 0 for c in counts),
            npu_only_every_profile=len(counts) == 5 and all(set(c) == {"NPU"} for c in counts),
            original_cpu_fp32_quality_pass={
                s: quality(row[s], reference[s], policy) for s in ("validation", "test")
            },
            same_graph_cpu_quality_pass={
                s: quality(row[s], cpu[row["id"]][s], policy) for s in ("validation", "test")
            },
            test_accuracy_delta_vs_original_cpu_pp=100
            * (row["test"]["accuracy"] - reference["test"]["accuracy"]),
            test_macro_f1_delta_vs_original_cpu_pp=100
            * (row["test"]["macro_f1"] - reference["test"]["macro_f1"]),
        )
    by_id = {r["id"]: r for r in rows}
    comparisons = audit(summary, policy)["comparisons"]
    for c in comparisons:
        a, b = by_id[c["candidate"]], by_id[c["direct"]]
        c["observed_npu_only_original_quality_speedup"] = bool(
            c.get("observed_accuracy_preserving_speedup")
            and a.get("npu_only_every_profile")
            and b.get("npu_only_every_profile")
            and all(a["original_cpu_fp32_quality_pass"].values())
            and all(b["original_cpu_fp32_quality_pass"].values())
        )
    return {
        "version": 1,
        "backend_request": record["backend_request"],
        "rows": rows,
        "comparisons": comparisons,
        "scope": "NPU requests are not assumed full offload. Report every primary profile's compute placement, original CPU FP32 quality, and all direct controls on the same requested backend. Mixed CPU/NPU paths remain measured results but cannot pass the NPU-only claim. Vendor compilation and runtime acceleration are available to direct ORT too. Different CPU/NPU service jobs are not a paired causal comparison; source FP32 does not prove internal FP32 arithmetic. No energy or end-to-end claim.",
    }
