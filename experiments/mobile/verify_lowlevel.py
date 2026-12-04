"""Recompute frozen host screening metrics, timing and selection from public records."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from common import digest, metrics, quality, safe_path


def verify_scores(score):
    matrix = np.asarray(score["confusion"])
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.dtype.kind not in "iu"
        or np.any(matrix < 0)
        or not 0 < matrix.sum() <= 10000
    ):
        raise ValueError("invalid confusion matrix")
    y, p = [], []
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            y.extend([i] * int(count))
            p.extend([j] * int(count))
    if metrics(y, p, len(matrix)) != score:
        raise ValueError("task metrics differ from confusion matrix")


def verify_timing(rounds, expected_repeats):
    medians = []
    for row in rounds:
        values = np.asarray(row["raw_ms"], dtype=float)
        if (
            values.ndim != 1
            or len(values) != expected_repeats
            or not np.isfinite(values).all()
            or np.any(values <= 0)
        ):
            raise ValueError("invalid raw timing")
        if row["p50_ms"] != float(np.median(values)) or row["p95_ms"] != float(
            np.percentile(values, 95)
        ):
            raise ValueError("timing summary differs from raw samples")
        medians.append(row["p50_ms"])
    return medians


def verify(folder):
    index = json.loads((folder / "index.json").read_text())
    data = {}
    for name, record in index["files"].items():
        p = safe_path(folder, name)
        if digest(p) != record["sha256"] or p.stat().st_size != record["bytes"]:
            raise ValueError("archive checksum mismatch")
        raw = gzip.decompress(p.read_bytes())

        if hashlib.sha256(raw).hexdigest() != record["raw_sha256"]:
            raise ValueError("raw checksum mismatch")
        data[name] = json.loads(raw)
    counts = {
        "models": 0,
        "attempts": 0,
        "executed": 0,
        "failed": 0,
        "selected": 0,
        "runtime_configurations": 0,
    }
    for name, report in data.items():
        if "validation-search" not in name:
            continue
        protocol = report["protocol"]
        policy = protocol["quality"]
        conditions = protocol["conditions"]
        timing = protocol["host_timing"]
        if not report["selection_frozen"] or report["test_outputs_accessed"]:
            raise ValueError("search was not frozen without test evaluation")
        for model in report["models"]:
            counts["models"] += 1
            rows = model["candidates"]
            counts["attempts"] += len(rows)
            original = next(r for r in rows if r["id"] == "direct-fp32")
            for row in rows:
                if row["status"] != "ok":
                    counts["failed"] += 1
                    if row["quality_vs_fp32"]:
                        raise ValueError("failed row marked eligible")
                    continue
                counts["executed"] += 1
                for score in row["validation"].values():
                    verify_scores(score)
                eligible = all(
                    quality(row["validation"][c], original["validation"][c], policy)
                    for c in conditions
                )
                if eligible != row["quality_vs_fp32"]:
                    raise ValueError("quality gate mismatch")
                medians = verify_timing(row["timing"], timing["repeats"])
                if (
                    len(medians) != timing["rounds"]
                    or medians != row["round_p50_ms"]
                    or float(np.median(medians)) != row["host_median_p50_ms"]
                ):
                    raise ValueError("primary timing mismatch")
            eligible = [r for r in rows if r["status"] == "ok" and r["quality_vs_fp32"]]
            direct = [r for r in eligible if r["transform"] == "direct"]
            if not direct:
                if model.get("selected_direct") or model.get("selected_rewrite"):
                    raise ValueError("selection without eligible direct")
                continue
            selected = min(direct, key=lambda r: (r["host_median_p50_ms"], r["id"]))
            if selected["id"] != model["selected_direct"]:
                raise ValueError("direct selection mismatch")
            for row in eligible:
                expected = all(
                    quality(row["validation"][c], selected["validation"][c], policy)
                    for c in conditions
                )
                if expected != row["quality_vs_selected_direct"]:
                    raise ValueError("direct quality gate mismatch")
            proposed = [
                r
                for r in eligible
                if r["transform"] != "direct" and r["quality_vs_selected_direct"]
            ]
            if proposed:
                chosen = min(proposed, key=lambda r: (r["host_median_p50_ms"], r["id"]))
                if (
                    model["selected_rewrite"] != chosen["id"]
                    or model["screening_speed_ratio"]
                    != selected["host_median_p50_ms"] / chosen["host_median_p50_ms"]
                ):
                    raise ValueError("rewrite selection mismatch")
                counts["selected"] += 1
                runtime_name = (
                    report["dataset"]
                    + "-"
                    + model["runtime_audit"]["file"].replace("/", "-")
                    + ".gz"
                )
                if index["files"][runtime_name]["raw_sha256"] != model["runtime_audit"]["sha256"]:
                    raise ValueError("runtime audit provenance mismatch")
                runtime = data[runtime_name]
                grid = {
                    (candidate, thread, memory, io)
                    for candidate in (selected["id"], chosen["id"])
                    for thread in runtime["protocol"]["threads"]
                    for memory in runtime["protocol"]["memory"]
                    for io in runtime["protocol"]["io"]
                }
                keys = [
                    (r["candidate"], r["threads"], r["memory"], r["io"]) for r in runtime["rows"]
                ]
                if len(keys) != len(grid) or set(keys) != grid:
                    raise ValueError("runtime configuration grid mismatch")
    for name, report in data.items():
        if "runtime-audit" not in name:
            continue
        for row in report["rows"]:
            medians = verify_timing(row["rounds"], report["protocol"]["repeats"])
            if (
                len(medians) != report["protocol"]["rounds"]
                or float(np.median(medians)) != row["median_p50_ms"]
            ):
                raise ValueError("runtime timing mismatch")
            counts["runtime_configurations"] += 1
    return {"verified": True, **counts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.folder)))
