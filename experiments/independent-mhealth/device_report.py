"""Recompute every frozen arm from hash-checked device outputs and raw traces."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mobile"))
from common import digest, load_bundle, metrics, quality, write
from report import cloud_record


def summarize(bundle, record):
    cases = {c["id"]: c for c in bundle["cases"]}
    if len(cases) != len(bundle["cases"]):
        raise ValueError("Duplicate frozen case")
    observed_ids = [r["id"] for r in record["cases"]]
    if len(observed_ids) != len(cases) or set(observed_ids) != set(cases):
        raise ValueError("Missing or duplicate frozen arm in device record")
    rows = []
    for observed in record["cases"]:
        case = cases[observed["id"]]
        row = {k: case[k] for k in ("id", "model_name", "arm", "size_bytes")}
        row.update(
            status=observed["status"],
            error=observed.get("error"),
            portable_model_sha256=case["sha256"],
        )
        rows.append(row)
        if observed["status"] != "ok":
            continue
        row["compiled_bytes"] = observed["compiled_bytes"]
        for split in ("validation", "test"):
            row[split] = metrics(
                bundle["data"][split]["labels"], observed[split]["predictions"], case["classes"]
            )
            row[split + "_host_tolerance_mismatches"] = observed[split]["host_tolerance_mismatches"]
            row[split + "_host_max_abs_error"] = observed[split]["host_max_abs_error"]
        timing = []
        if len(observed["raw_profiles"]) != 5:
            raise ValueError("Expected five frozen device rounds")
        for profile in observed["raw_profiles"]:
            summary = profile["execution_summary"]
            values = np.asarray(summary.get("all_inference_times", []), dtype=float)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("Missing/invalid raw vendor trace")
            timing.append(
                {
                    "median_us": float(np.median(values)),
                    "p95_us": float(np.percentile(values, 95)),
                    "min_us": float(values.min()),
                    "max_us": float(values.max()),
                    "samples": len(values),
                    "vendor_estimate_us": summary["estimated_inference_time"],
                    "device": profile.get("device"),
                    "compute_units": sorted(
                        {
                            str(x.get("compute_unit", "UNKNOWN"))
                            for x in profile.get("execution_detail", [])
                        }
                    ),
                }
            )
        row["rounds"] = timing
        row["median_of_round_medians_us"] = float(np.median([t["median_us"] for t in timing]))
    comparisons = []
    for model in sorted({r["model_name"] for r in rows}):
        group = {r["arm"]: r for r in rows if r["model_name"] == model}
        ref = group.get("reference")
        result = {"model": model, "observed_panel_acceptance": False}
        comparisons.append(result)
        if not ref or ref["status"] != "ok":
            result["reason"] = "Device reference incomplete"
            continue
        for row in group.values():
            if row["status"] == "ok":
                for split in ("validation", "test"):
                    row[split + "_quality_pass"] = quality(
                        row[split], ref[split], bundle["protocol"]["quality"]
                    )
        candidate, control = group["layerwise"], group["ort_tuned"]
        if any(r["status"] != "ok" for r in (candidate, control)):
            result["reason"] = "Frozen candidate/control incomplete"
            continue
        reductions = [
            1 - a["median_us"] / b["median_us"]
            for a, b in zip(candidate["rounds"], control["rounds"], strict=True)
        ]
        size = 1 - candidate["size_bytes"] / control["size_bytes"]
        identical_graph = candidate["portable_model_sha256"] == control["portable_model_sha256"]
        result.update(
            same_portable_graph=identical_graph,
            faster_rounds=sum(delta > 0 for delta in reductions),
            portable_size_reduction=size,
            compiled_size_reduction=1 - candidate["compiled_bytes"] / control["compiled_bytes"],
            round_latency_reductions=reductions,
            candidate_test_pass=candidate["test_quality_pass"],
            control_test_pass=control["test_quality_pass"],
            observed_panel_acceptance=bool(
                record["complete"]
                and not identical_graph
                and candidate["test_quality_pass"]
                and control["test_quality_pass"]
                and size >= 0.1
                and len(reductions) == 5
                and min(reductions) >= 0.05
            ),
        )
    identical = []
    for sha in sorted({r["portable_model_sha256"] for r in rows}):
        group = [r for r in rows if r["portable_model_sha256"] == sha]
        if len(group) > 1:
            identical.append(
                {
                    "sha256": sha,
                    "cases": [r["id"] for r in group],
                    "observed_medians_us": [r.get("median_of_round_medians_us") for r in group],
                    "interpretation": "Identical portable graph; timing differences cannot establish an algorithmic advantage.",
                }
            )
    return {
        "identical_graph_controls": identical,
        "complete": record["complete"],
        "device": record["device"],
        "backend": record["backend_request"],
        "rows": rows,
        "comparisons": comparisons,
        "limits": "Vendor cloud panel, no controlled physical-unit/thermal pairing, energy or end-to-end latency; no device-driven reselection.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--cloud", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="Offline archive with manifest, collected and summary"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh output directory to preserve the original evidence")
    if args.replay:
        if args.bundle or args.cloud:
            parser.error("Use --replay OR --bundle with --cloud")
        bundle_path = args.replay / "manifest.json"
        bundle = json.loads(bundle_path.read_text())
        previous = json.loads((args.replay / "summary.json").read_text())
        if digest(HERE / "device-analysis.json") != previous["analysis_sha256"]:
            raise ValueError("Device analysis plan changed")
        if digest(args.replay / "collected.json.gz") != previous["collected_sha256"]:
            raise ValueError("Collected archive checksum mismatch")
        with gzip.open(args.replay / "collected.json.gz", "rt") as stream:
            record = json.load(stream)
        if digest(bundle_path) != record["bundle_sha256"]:
            raise ValueError("Archived bundle mismatch")
    else:
        if not args.bundle or not args.cloud:
            parser.error("Provide --bundle and --cloud")
        bundle_path = args.bundle / "manifest.json"
        bundle = load_bundle(args.bundle)
        record = cloud_record(args.bundle, bundle, args.cloud)
    if bundle["source_protocol_sha256"] != digest(HERE / "protocol.json"):
        raise ValueError("Protocol changed after bundle freeze")
    result = summarize(bundle, record)
    result.update(
        bundle_sha256=digest(bundle_path),
        protocol_sha256=digest(HERE / "protocol.json"),
        analysis_sha256=digest(HERE / "device-analysis.json"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(args.out / "collected.json.gz"), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(record, allow_nan=False).encode())
    result["collected_sha256"] = digest(args.out / "collected.json.gz")
    write(args.out / "summary.json", result)
    write(args.out / "manifest.json", bundle)
    print(json.dumps(result["comparisons"], indent=2))


if __name__ == "__main__":
    main()
