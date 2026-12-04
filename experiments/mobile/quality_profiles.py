"""Read supplementary timing from already completed labeled inference jobs.

This collector never submits hardware jobs and never changes the primary experiment.
Timing-to-input correspondence is not assumed from the number of returned outputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cloud import client_from_environment
from common import digest, safe_path, write

from kerneloom.contracts import output_directory


def collect(client, source, out):
    plan = json.loads((source / "plan.json").read_text())
    state = json.loads((source / "state.json").read_text())
    if state["plan_sha256"] != digest(source / "plan.json") or not state["complete"]:
        raise ValueError("requires a complete, hash-matched cloud journal")
    records = []
    index = {
        "version": 1,
        "hardware_jobs_submitted": 0,
        "bundle_sha256": plan["bundle_sha256"],
        "plan_sha256": state["plan_sha256"],
        "scope": "Supplementary observations from existing labeled-inference jobs (profile=False). Primary five-job profile results and frozen candidates are unchanged. Trace samples are not assumed to map one-to-one to input rows.",
        "records": records,
    }
    with output_directory(out) as dest:
        for case in plan["cases"]:
            for task in case["tasks"]:
                if task["kind"] != "quality":
                    continue
                entry = state["jobs"][case["id"]][task["key"]]
                if entry["status"] != "done":
                    raise ValueError("quality job not collected")
                job = client.get_job(entry["job_id"])
                if not job.get_status().success:
                    raise ValueError("quality job is not successful on the service")
                profile = job.download_profile()
                file = safe_path(dest, case["id"] + "--" + task["key"] + ".json")
                write(file, profile)
                summary = profile.get("execution_summary", {})
                values = np.asarray(summary.get("all_inference_times", []), dtype=float)
                row = {
                    "case": case["id"],
                    "split": task["split"],
                    "job_id": entry["job_id"],
                    "profiling": getattr(job, "profiling", None),
                    "requested_input_count": task["end"] - task["start"],
                    "file": file.name,
                    "sha256": digest(file),
                    "status": "timing_unavailable",
                }
                records.append(row)
                if values.size:
                    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0):
                        raise ValueError("invalid supplementary timing samples")
                    row.update(
                        status="ok",
                        trace_samples=len(values),
                        trace_median_ms=float(np.median(values) / 1000),
                        trace_p95_ms=float(np.percentile(values, 95) / 1000),
                        trace_min_ms=float(np.min(values) / 1000),
                        vendor_estimate_ms=(
                            summary["estimated_inference_time"] / 1000
                            if type(summary.get("estimated_inference_time")) in (int, float)
                            and np.isfinite(summary["estimated_inference_time"])
                            and summary["estimated_inference_time"] > 0
                            else None
                        ),
                    )
        write(dest / "index.json", index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = collect(client_from_environment(), args.state, args.out)
    print(json.dumps({"hardware_jobs_submitted": 0, "downloaded": len(result["records"])}))
