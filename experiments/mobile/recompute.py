"""Recompute published cloud scores and timings without credentials or source inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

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
    audit_file = folder / "audit.json"
    if audit_file.exists() and audit(result, bundle["protocol"]["quality"]) != json.loads(
        audit_file.read_text()
    ):
        raise ValueError("published comparison audit differs from recomputed measurements")
    return {"verified": True, "complete": result["complete"], "cases": len(result["rows"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder)))
