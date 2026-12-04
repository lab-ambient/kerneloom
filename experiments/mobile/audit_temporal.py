"""Audit a frozen graph-rewrite candidate against every executed direct ORT control.

No recipe is reselected on test results. No file-size requirement is used to infer
speed. Vendor jobs are not assumed paired or statistically independent trials.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from common import quality, write


def audit(summary, policy):
    cloud = summary["kind"] == "qualcomm_cloud"
    if not cloud and summary["kind"] != "host_cpu":
        raise ValueError("requires measured cloud or host CPU results")
    timing_key = "vendor_trace_round_median_ms" if cloud else "round_p50_ms"
    comparisons = []
    for candidate in summary["rows"]:
        if candidate.get("family") not in ("temporal", "rewrite"):
            continue
        for direct in summary["rows"]:
            if direct.get("family") != "direct" or direct["model"] != candidate["model"]:
                continue
            row = {"candidate": candidate["id"], "direct": direct["id"], "status": "incomplete"}
            comparisons.append(row)
            if not summary["complete"] or summary["smoke_only"] or summary.get("emulator"):
                continue
            if candidate["status"] != "ok" or direct["status"] != "ok":
                continue
            a = np.asarray(direct.get(timing_key, []), dtype=float)
            b = np.asarray(candidate.get(timing_key, []), dtype=float)
            if len(a) != 5 or len(b) != 5:
                continue
            if not np.isfinite(a).all() or not np.isfinite(b).all() or min(*a, *b) <= 0:
                raise ValueError("invalid trace medians")
            q = {s: quality(candidate[s], direct[s], policy) for s in ("validation", "test")}
            reduction = 1 - float(np.median(b) / np.median(a))
            # Conservative descriptive separation: no arbitrary job-index pairing.
            separated = bool(a.min() / b.max() > 1.05)
            row.update(
                status="complete",
                validation_quality_pass=q["validation"],
                test_quality_pass=q["test"],
                test_accuracy_delta_pp=100
                * (candidate["test"]["accuracy"] - direct["test"]["accuracy"]),
                test_macro_f1_delta_pp=100
                * (candidate["test"]["macro_f1"] - direct["test"]["macro_f1"]),
                trace_latency_reduction=reduction,
                direct_trace_round_medians_ms=a.tolist(),
                candidate_trace_round_medians_ms=b.tolist(),
                all_round_ranges_separated_by_5_percent=separated,
                observed_accuracy_preserving_speedup=bool(
                    q["validation"] and q["test"] and separated
                ),
            )
            if candidate.get("family") == "rewrite":
                reference = next(
                    (
                        r
                        for r in summary["rows"]
                        if r.get("arm") == "fp32"
                        and r["model"] == candidate["model"]
                        and r["status"] == "ok"
                    ),
                    None,
                )
                reference_ok = {
                    s: bool(reference is not None and quality(candidate[s], reference[s], policy))
                    for s in ("validation", "test")
                }
                row["fp32_validation_quality_pass"] = reference_ok["validation"]
                row["fp32_test_quality_pass"] = reference_ok["test"]
                row["observed_accuracy_preserving_speedup"] &= all(reference_ok.values())
    return {
        "version": 1,
        "policy": policy,
        "comparisons": comparisons,
        "scope": (
            "Every direct control retained; no test-based selection. Five vendor jobs, median of all raw samples per job, including initial calls. Range separation is descriptive, not a confidence interval or independent paired confirmation. Zero observed quality loss is not a guarantee on future data. No file-size, energy, RAM or end-to-end inference claim."
            if cloud
            else "Host CPU confirmation on frozen graphs; no graph reselection. Five shuffled resident-session rounds after declared warmups. Median of raw round medians, with quality checked against both each direct control and FP32. Min-direct/max-candidate ratio >1.05 is descriptive consistency, not statistical significance, phone evidence, or an energy/RAM claim."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(
        args.out,
        audit(
            json.loads(args.summary.read_text()), json.loads(args.protocol.read_text())["quality"]
        ),
    )
