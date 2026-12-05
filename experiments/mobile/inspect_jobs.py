"""Read existing job status/placement without submitting or modifying hardware work."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from cloud import client_from_environment
from common import digest, write

from kerneloom.contracts import output_directory


def placement(profile):
    units = Counter(
        str(row.get("compute_unit", "UNKNOWN")).upper()
        for row in profile.get("execution_detail", [])
    )
    return {
        "operator_counts": dict(units),
        "npu_only_observed": bool(units) and set(units) == {"NPU"},
    }


def collect(client, jobs, out):
    if (
        not 1 <= len(jobs) <= 20
        or len(set(jobs)) != len(jobs)
        or any(not re.fullmatch(r"j[a-z0-9]{6,32}", job) for job in jobs)
    ):
        raise ValueError("provide 1..20 distinct service job IDs")
    records = []
    with output_directory(out) as dest:
        for ident in jobs:
            job = client.get_job(ident)
            status = job.get_status()
            row = {"job_id": ident, "status": str(status), "profile": None}
            records.append(row)
            if status.success:
                try:
                    profile = job.download_profile()
                    path = dest / f"{ident}.json"
                    write(path, profile)
                    row.update(profile=path.name, sha256=digest(path), placement=placement(profile))
                except Exception as error:  # noqa: BLE001 - preserve unavailable profile explicitly
                    row["profile_error_type"] = type(error).__name__
        write(dest / "index.json", {"hardware_jobs_submitted": 0, "jobs": records})
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, help="comma-separated existing job IDs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(client_from_environment(), args.jobs.split(","), args.out)))
