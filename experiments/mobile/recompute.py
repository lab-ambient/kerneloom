"""Recompute published cloud scores and timings without credentials or source inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from audit_temporal import audit
from common import digest, safe_path
from report import summarize


def verify(folder):
    index = json.loads((folder / "index.json").read_text())
    for name, entry in index["files"].items():
        path = safe_path(folder, name)
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"published evidence checksum mismatch: {name}")
    raw = gzip.decompress((folder / "manifest.json.gz").read_bytes())
    bundle_hash = hashlib.sha256(raw).hexdigest()
    if bundle_hash != index["bundle_sha256"]:
        raise ValueError("published bundle identity mismatch")
    bundle = json.loads(raw)
    record = json.loads(gzip.decompress((folder / "collected.json.gz").read_bytes()))
    result = summarize(bundle, record, bundle_hash)
    if result != json.loads((folder / "summary.json").read_text()):
        raise ValueError("published summary differs from recomputed measurements")
    supplementary = folder / "quality-profiles.json.gz"
    if supplementary.exists():
        extra = json.loads(gzip.decompress(supplementary.read_bytes()))
        if extra["index"]["bundle_sha256"] != bundle_hash:
            raise ValueError("supplementary bundle identity mismatch")
        for row in extra["index"]["records"]:
            raw_profile = extra["profiles"][row["file"]]
            raw_bytes = (json.dumps(raw_profile, indent=2, allow_nan=False) + "\n").encode()
            if hashlib.sha256(raw_bytes).hexdigest() != row["sha256"]:
                raise ValueError("supplementary profile checksum mismatch")
            values = np.asarray(
                raw_profile.get("execution_summary", {}).get("all_inference_times", []), dtype=float
            )
            if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("invalid supplementary trace")
            if not len(values):
                if row["status"] != "timing_unavailable":
                    raise ValueError("supplementary timing incorrectly available")
                continue
            expected = {
                "status": "ok",
                "trace_samples": len(values),
                "trace_median_ms": float(np.median(values) / 1000),
                "trace_p95_ms": float(np.percentile(values, 95) / 1000),
                "trace_min_ms": float(np.min(values) / 1000),
            }
            estimate = raw_profile.get("execution_summary", {}).get("estimated_inference_time")
            expected["vendor_estimate_ms"] = (
                estimate / 1000
                if type(estimate) in (int, float) and np.isfinite(estimate) and estimate > 0
                else None
            )
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("supplementary statistics differ from raw trace")
    audit_file = folder / "audit.json"
    if audit_file.exists() and audit(result, bundle["protocol"]["quality"]) != json.loads(
        audit_file.read_text()
    ):
        raise ValueError("published comparison audit differs from recomputed measurements")
    accelerator_file = folder / "accelerator-audit.json"
    if accelerator_file.exists():
        from audit_accelerator import audit_accelerator

        cpu = index["cpu_reference"]
        cpu_path = safe_path(Path(__file__).resolve().parents[2], cpu["path"])
        if digest(cpu_path) != cpu["sha256"]:
            raise ValueError("CPU quality reference checksum mismatch")
        expected = audit_accelerator(
            result, record, json.loads(cpu_path.read_text()), bundle["protocol"]["quality"]
        )
        if expected != json.loads(accelerator_file.read_text()):
            raise ValueError("accelerator placement/quality audit differs from raw evidence")
    qnn_file = folder / "qnn-io-audit.json"
    if qnn_file.exists():
        from audit_qnn_io import audit_qnn_io

        if not accelerator_file.exists() or set(index.get("qnn_io_control", {})) != {
            "summary",
            "record",
            "plan",
        }:
            raise ValueError("QNN I/O verification requires complete accelerator references")
        references = {}
        for key, entry in index["qnn_io_control"].items():
            path = safe_path(Path(__file__).resolve().parents[2], entry["path"])
            if digest(path) != entry["sha256"]:
                raise ValueError("QNN I/O control checksum mismatch")
            data = path.read_bytes()
            references[key] = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
        expected = audit_qnn_io(
            references["summary"],
            result,
            references["record"],
            record,
            json.loads(cpu_path.read_text()),
            bundle["protocol"]["quality"],
            (references["plan"], json.loads((folder / "plan.json").read_text())),
        )
        if expected != json.loads(qnn_file.read_text()):
            raise ValueError("QNN I/O audit differs from retained evidence")
    return {"verified": True, "complete": result["complete"], "cases": len(result["rows"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder)))
