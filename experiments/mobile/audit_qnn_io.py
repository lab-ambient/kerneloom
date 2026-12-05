"""Single-option QNN boundary ablation; keep vendor tuning distinct from graph rewrites."""

import numpy as np
from audit_accelerator import audit_accelerator
from cloud import BACKENDS
from common import quality


def audit_qnn_io(control, tuned, control_record, tuned_record, cpu, policy, plans):
    original, followup = plans
    if original["backend"] != "onnx_npu" or followup["backend"] != "onnx_npu_qnn_io":
        raise ValueError("requires the declared QNN I/O ablation backends")
    for p in plans:
        if (p["compile_options"], p["inference_options"]) != BACKENDS[p["backend"]]:
            raise ValueError("unexpected QNN experiment options")
    for key in ("bundle_sha256", "device", "compile_options", "chunk_size"):
        if original[key] != followup[key]:
            raise ValueError("QNN ablation changed more than inference options")
    controls = {c["id"]: c for c in original["cases"]}
    if len(followup["cases"]) != 1 or followup["cases"][0] != controls.get(
        followup["cases"][0]["id"]
    ):
        raise ValueError("follow-up must retain one identical frozen case and task plan")
    ident = followup["cases"][0]["id"]
    if tuned_record["selected_case_ids"] != [ident] or [r["id"] for r in tuned["rows"]] != [ident]:
        raise ValueError("unexpected follow-up case set")
    for summary, record, plan in (
        (control, control_record, original),
        (tuned, tuned_record, followup),
    ):
        if summary["kind"] != "qualcomm_cloud" or record["backend_request"] != plan["backend"]:
            raise ValueError("wrong evidence kind or backend")
        if summary["bundle_sha256"] != plan["bundle_sha256"]:
            raise ValueError("plan and result bundle identities differ")
    if control_record["device"] != tuned_record["device"]:
        raise ValueError("QNN device snapshots differ")
    ca = audit_accelerator(control, control_record, cpu, policy)
    ta = audit_accelerator(tuned, tuned_record, cpu, policy)
    before = next(r for r in control["rows"] if r["id"] == ident)
    after = tuned["rows"][0]
    if before["arm"] != "direct_static_qdq" or after["arm"] != "direct_static_qdq":
        raise ValueError("only the prespecified direct static-QDQ arm is allowed")
    result = {"version": 1, "id": ident, "status": "incomplete"}
    if before["status"] != "ok" or after["status"] != "ok":
        return result
    a, b = [np.asarray(r.get("vendor_trace_round_median_ms", []), float) for r in (before, after)]
    if any(v.shape != (5,) or not np.isfinite(v).all() or np.any(v <= 0) for v in (a, b)):
        raise ValueError("requires all five valid trace medians in each arm")
    placement_before = next(r for r in ca["rows"] if r["id"] == ident)
    placement_after = next(r for r in ta["rows"] if r["id"] == ident)
    q = {s: quality(after[s], before[s], policy) for s in ("validation", "test")}
    original_quality = placement_after["same_graph_cpu_quality_pass"]
    separated = bool(a.min() / b.max() > 1.05)
    result.update(
        status="complete",
        control_round_medians_ms=a.tolist(),
        tuned_round_medians_ms=b.tolist(),
        trace_latency_reduction=1 - float(np.median(b) / np.median(a)),
        all_round_ranges_separated_by_5_percent=separated,
        quality_vs_control=q,
        control_placement_and_quality=placement_before,
        tuned_placement_and_quality=placement_after,
        cpu_boundary_eliminated_all_profiles=bool(
            len(placement_before["profile_operator_counts"]) == 5
            and all(c.get("CPU", 0) > 0 for c in placement_before["profile_operator_counts"])
            and placement_after["npu_only_every_profile"]
        ),
        observed_same_graph_quality_preserving_speedup=bool(
            separated and all(q.values()) and all(original_quality.values())
        ),
        scope="Identical static-QDQ source graph with one explicit vendor option. Five noninterleaved service profiles per configuration; range separation is descriptive, not a causal or statistical guarantee. Full original validation/test quality. Not a Kerneloom algorithm advantage, FP32-quality guarantee, or energy measurement.",
    )
    return result
