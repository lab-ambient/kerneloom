"""Derive task metrics and validation-only comparisons; retain failed and incomplete arms."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
from common import digest, load_bundle, metrics, quality, safe_path, write


def summarize(bundle, record, bundle_hash):
    if record["bundle_sha256"] != bundle_hash:
        raise ValueError("results belong to a different bundle")
    cases = {c["id"]: c for c in bundle["cases"]}
    seen = set()
    rows = []
    for result in record["cases"]:
        ident = result["id"]
        if ident in seen or ident not in cases:
            raise ValueError("duplicate/unknown case in results")
        seen.add(ident)
        case = cases[ident]
        row = {
            "id": ident,
            "model": case["model_name"],
            "arm": case["arm"],
            "status": result["status"],
            "error": result.get("error"),
            "size_bytes": case.get("size_bytes"),
        }
        if "family" in case:
            row["family"] = case["family"]
        rows.append(row)
        if result["status"] not in ("ok", "incompatible"):
            continue
        for split in ("validation", "test"):
            predictions = result[split]["predictions"]
            labels = bundle["data"][split]["labels"]
            if len(predictions) != len(labels):
                row.update(
                    status="incomplete",
                    error=f"{split} only {len(predictions)}/{len(labels)} samples",
                )
                break
            row[split] = metrics(labels, predictions, case["classes"])
            row[f"{split}_host_tolerance_mismatches"] = result[split].get(
                "host_tolerance_mismatches"
            )
        if (
            bundle["protocol"]["version"] >= 2
            and record["kind"] in ("host_cpu", "android_cpu")
            and any(
                row.get(f"{split}_host_tolerance_mismatches", 0) or 0
                for split in ("validation", "test")
            )
        ):
            row.update(
                status="incompatible",
                error="Host output parity failed; excluded from deployment selection",
            )
        if row["status"] != "ok":
            continue
        rounds = result.get("rounds", [])
        if not rounds or len({r["index"] for r in rounds}) != len(rounds):
            row.update(status="incomplete", error="missing/duplicate timing rounds")
            continue
        full_timing = (
            len(rounds) == bundle["protocol"]["rounds"]
            and {r["index"] for r in rounds} == set(range(bundle["protocol"]["rounds"]))
            and all(len(r["samples_ms"]) == bundle["protocol"]["repeats"] for r in rounds)
        )
        row["full_timing_protocol"] = full_timing
        p50s = []
        for r in sorted(rounds, key=lambda r: r["index"]):
            samples = np.asarray(r["samples_ms"], dtype=float)
            if (
                samples.ndim != 1
                or not len(samples)
                or not np.isfinite(samples).all()
                or np.any(samples <= 0)
            ):
                raise ValueError("invalid latency samples")
            p50s.append(float(np.median(samples)))
        row.update(
            round_p50_ms=p50s,
            p50_ms=float(np.median(p50s)),
            timing_rounds=len(rounds),
            raw_sample_count=sum(len(r["samples_ms"]) for r in rounds),
        )
        row["p95_ms"] = float(np.median([np.percentile(r["samples_ms"], 95) for r in rounds]))
        row["p99_ms"] = float(np.median([np.percentile(r["samples_ms"], 99) for r in rounds]))
        row["observed_max_ms"] = float(max(max(r["samples_ms"]) for r in rounds))
    expected_ids = set(record.get("selected_case_ids", cases))
    if seen != expected_ids:
        raise ValueError("missing/unexpected case records")
    comparisons = []
    p = bundle["protocol"]["quality"]
    for model in sorted({r["model"] for r in rows}):
        group = [r for r in rows if r["model"] == model and r["status"] == "ok"]
        baseline = next((r for r in group if r["arm"] == "fp32"), None)
        comparison = {"model": model, "status": "no_feasible_candidate"}
        comparisons.append(comparison)
        if baseline is None:
            comparison["reason"] = "FP32 quality/timing reference missing"
            continue
        for row in group:
            row["validation_quality_pass"] = quality(row["validation"], baseline["validation"], p)
            row["test_quality_pass"] = quality(row["test"], baseline["test"], p)
        valid = [r for r in group if r["validation_quality_pass"]]
        direct = [
            r
            for r in valid
            if r.get("family") == "direct"
            or r["arm"] in ("fp32", "direct_dynamic_int8", "direct_static_qdq")
        ]
        proposed = [r for r in valid if r["arm"] != "svd_fp32"]
        if not direct or not proposed:
            continue
        d = min(direct, key=lambda r: (r["p50_ms"], r["id"]))
        k = min(proposed, key=lambda r: (r["p50_ms"], r["id"]))
        paired = len(d["round_p50_ms"]) == len(k["round_p50_ms"]) == bundle["protocol"]["rounds"]
        ratios = (
            [a / b for a, b in zip(d["round_p50_ms"], k["round_p50_ms"], strict=True)]
            if paired
            else []
        )
        strict = (
            not record["smoke_only"]
            and record.get("complete", False)
            and not record.get("emulator", False)
            and record["kind"] != "qualcomm_cloud"
            and k["full_timing_protocol"]
            and d["full_timing_protocol"]
            and k["test_quality_pass"]
            and d["test_quality_pass"]
            and k["size_bytes"] <= 0.9 * d["size_bytes"]
            and paired
            and min(ratios) > 1.05
        )
        comparison.update(
            status="selected_on_validation",
            direct=d["id"],
            kerneloom=k["id"],
            direct_test_pass=d["test_quality_pass"],
            kerneloom_test_pass=k["test_quality_pass"],
            p50_ratio=d["p50_ms"] / k["p50_ms"],
            size_reduction=1 - k["size_bytes"] / d["size_bytes"],
            paired_round_ratios=ratios,
            strict_exploratory_win=bool(strict),
        )
    if record["kind"] == "qualcomm_cloud":
        for row in rows:
            if "p50_ms" in row:
                row["vendor_median_estimate_ms"] = row.pop("p50_ms")
                row["vendor_estimates_ms"] = row.pop("round_p50_ms")
                for key in ("p95_ms", "p99_ms", "observed_max_ms"):
                    row.pop(key, None)
        raw_cases = {r["id"]: r for r in record["cases"]}
        for row in rows:
            traces = []
            for profile in raw_cases[row["id"]].get("raw_profiles", []):
                values = profile.get("execution_summary", {}).get("all_inference_times")
                if values is None or len(values) == 0:
                    continue
                samples = np.asarray(values, dtype=float)
                if samples.ndim != 1 or not np.isfinite(samples).all() or np.any(samples <= 0):
                    raise ValueError("invalid vendor inference trace")
                traces.append(samples / 1000)
            if traces:
                row["vendor_trace_round_median_ms"] = [float(np.median(t)) for t in traces]
                row["vendor_trace_round_p95_ms"] = [float(np.percentile(t, 95)) for t in traces]
                row["vendor_trace_median_ms"] = float(
                    np.median(row["vendor_trace_round_median_ms"])
                )
                row["vendor_trace_p95_ms"] = float(np.median(row["vendor_trace_round_p95_ms"]))
                row["vendor_trace_samples"] = sum(len(t) for t in traces)
                row["vendor_trace_scope"] = (
                    "All vendor-reported inference samples, including initial calls; median of per-job medians/p95. No samples discarded. Not an independent end-to-end or battery measurement."
                )
        for comparison in comparisons:
            if "p50_ratio" in comparison:
                comparison["vendor_estimate_ratio"] = comparison.pop("p50_ratio")
                comparison.pop("paired_round_ratios", None)
    return {
        "version": 1,
        "kind": record["kind"],
        "bundle_sha256": bundle_hash,
        "smoke_only": record["smoke_only"],
        "emulator": record.get("emulator", False),
        "complete": record.get("complete", False),
        "rows": rows,
        "comparisons": comparisons,
        "scope": "Validation-only selection; test quality never reselects a candidate. Timing wins are exploratory, not independent held-out timing confirmation. Host/emulator runs are not phone evidence. Clean-input classification only; no noise/dropout or continuous-event study.",
    }


def cloud_record(root, bundle, cloud):
    plan = json.loads((cloud / "plan.json").read_text())
    state = json.loads((cloud / "state.json").read_text())
    if state["plan_sha256"] != digest(cloud / "plan.json") or plan["bundle_sha256"] != digest(
        root / "manifest.json"
    ):
        raise ValueError("cloud provenance mismatch")
    record = {
        "version": 1,
        "kind": "qualcomm_cloud",
        "bundle_sha256": plan["bundle_sha256"],
        "smoke_only": bundle["smoke_only"],
        "complete": state["complete"],
        "selected_case_ids": [c["id"] for c in plan["cases"]],
        "cases": [],
        "device": state["device_snapshot"],
        "backend_request": plan["backend"],
        "profile_scope": "Vendor estimated inference time in microseconds converted to ms, one summary per job, NOT p50/p95 of individual calls. Raw profiles retained; no paired-round superiority claim.",
        "energy_j": None,
        "sdk_version": state["sdk_version"],
    }
    cases = {c["id"]: c for c in bundle["cases"]}
    for item in plan["cases"]:
        case = cases[item["id"]]
        row = {"id": item["id"], "status": "incomplete", "rounds": [], "raw_profiles": []}
        record["cases"].append(row)
        if item["build_status"] != "ready":
            row.update(status="failed", error=item["build_error"])
            continue
        jobs = state["jobs"].get(item["id"], {})
        if any(jobs.get(t["key"], {}).get("status") != "done" for t in item["tasks"]):
            row["error"] = (
                "One or more compile/profile/quality jobs are pending, failed, or ambiguous"
            )
            continue
        split_outputs = {"validation": [], "test": []}
        for task in item["tasks"]:
            if task["kind"] == "compile":
                compiled = jobs[task["key"]]
                for relative, sha in compiled.get("compiled_files", {}).items():
                    if digest(safe_path(cloud, relative)) != sha:
                        raise ValueError("compiled artifact checksum mismatch")
                row["compiled_bytes"] = compiled.get("compiled_bytes")
                continue
            job = jobs[task["key"]]
            file = safe_path(cloud, job["file"])
            if digest(file) != job["sha256"]:
                raise ValueError("cloud result checksum mismatch")
            if task["kind"] == "profile":
                profile = json.loads(file.read_text())
                estimate = profile.get("execution_summary", {}).get("estimated_inference_time")
                if (
                    not isinstance(estimate, (int, float))
                    or not np.isfinite(estimate)
                    or estimate <= 0
                ):
                    row["error"] = "Vendor profile timing unavailable"
                    break
                row["rounds"].append({"index": task["round"], "samples_ms": [estimate / 1000]})
                row["raw_profiles"].append(profile)
            else:
                values = np.fromfile(file, "<f4").reshape(-1, case["classes"])
                if values.shape[0] != task["end"] - task["start"] or not np.isfinite(values).all():
                    raise ValueError("cloud tensor shape/value mismatch")
                split_outputs[task["split"]].append(values)
        else:
            for split, parts in split_outputs.items():
                logits = np.concatenate(parts)
                expected = np.fromfile(safe_path(root, case[f"{split}_expected"]), "<f4").reshape(
                    -1, case["classes"]
                )
                if logits.shape != expected.shape:
                    raise ValueError("cloud evaluation incomplete")
                row[split] = {
                    "predictions": logits.argmax(1).tolist(),
                    "count": len(logits),
                    "host_max_abs_error": float(np.max(np.abs(logits - expected))),
                    "host_tolerance_mismatches": int(
                        (np.abs(logits - expected) > 1e-3 + 1e-3 * np.abs(expected)).sum()
                    ),
                }
            row["status"] = "ok"
    return record


def render(summary):
    lines = []
    cloud = summary["kind"] == "qualcomm_cloud"
    for r in summary["rows"]:

        def num(value, percent=False):
            return "—" if value is None else f"{value * (100 if percent else 1):.3f}"

        lines.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(v))}</td>"
                for v in [
                    r["id"],
                    r["status"],
                    num(r.get("validation", {}).get("accuracy"), True),
                    num(r.get("test", {}).get("accuracy"), True),
                    num(r.get("test", {}).get("macro_f1"), True),
                    num(r.get("vendor_median_estimate_ms") if cloud else r.get("p50_ms")),
                    *(
                        [
                            num(r.get("vendor_trace_median_ms")),
                            num(r.get("vendor_trace_p95_ms")),
                            r.get("vendor_trace_samples", "—"),
                        ]
                        if cloud
                        else []
                    ),
                    r.get("size_bytes", "—"),
                    r.get("test_quality_pass", "—"),
                    r.get("error") or "",
                ]
            )
            + "</tr>"
        )
    heading = "Median vendor estimates (ms)" if cloud else "Median round p50 (ms)"
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Kerneloom device comparison</title>
<style>body{font:15px system-ui;background:#f5f3ee;color:#242b30;margin:40px;line-height:1.5}h1{font-size:32px}table{border-collapse:collapse;background:white;font-size:13px}th,td{padding:10px;text-align:left;border-bottom:1px solid #ddd}main{overflow:auto}pre{white-space:pre-wrap}</style><h1>Kerneloom / Device evidence</h1>"""
        + f"<p>{html.escape(summary['kind'])} · Smoke: {summary['smoke_only']} · Complete: {summary['complete']}</p><p>{html.escape(summary['scope'])}</p>"
        + (
            "<p>Vendor estimates and raw trace statistics are separate. Trace median/p95 summarize all service-reported samples, including initial calls; no samples are discarded. They are not independent end-to-end timings. Inspect device identities and layer placement.</p>"
            if cloud
            else ""
        )
        + "<main><table><thead><tr><th>Case</th><th>Status</th><th>Val accuracy %</th><th>Test accuracy %</th><th>Test macro F1 %</th><th>"
        + heading
        + "</th>"
        + (
            "<th>Trace median (ms)</th><th>Trace p95 (ms)</th><th>Trace samples</th>"
            if cloud
            else ""
        )
        + "<th>Source ONNX bytes</th><th>Test gate</th><th>Error</th></tr></thead><tbody>"
        + "".join(lines)
        + "</tbody></table></main><h2>Validation-selected comparisons</h2><pre>"
        + html.escape(json.dumps(summary["comparisons"], indent=2))
        + "</pre></html>"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--results", type=Path)
    group.add_argument("--cloud", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    bundle = load_bundle(a.bundle)
    record = (
        cloud_record(a.bundle, bundle, a.cloud) if a.cloud else json.loads(a.results.read_text())
    )
    summary = summarize(bundle, record, digest(a.bundle / "manifest.json"))
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "summary.json", summary)
    if a.cloud:
        write(a.out / "collected.json", record)
    (a.out / "report.html").write_text(render(summary))
    print(json.dumps({"report": str(a.out / "report.html"), "cases": len(summary["rows"])}))


if __name__ == "__main__":
    main()
