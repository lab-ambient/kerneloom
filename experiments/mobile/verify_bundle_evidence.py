"""Verify portable graph evidence without extracting files or downloading input data."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from common import digest, quality
from verify_lowlevel import verify_scores, verify_timing


def verify(folder):
    index = json.loads((folder / "index.json").read_text())
    archive = folder / "portable-graphs.tar.gz"
    if (
        digest(archive) != index["archive_sha256"]
        or archive.stat().st_size != index["archive_bytes"]
    ):
        raise ValueError("portable graph archive checksum mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if (
            len({m.name for m in members}) != len(members)
            or any(not m.isfile() or m.size > 512 * 1024**2 for m in members)
            or sum(m.size for m in members) > 512 * 1024**2
        ):
            raise ValueError("invalid archive members")
        files = {m.name: tar.extractfile(m).read() for m in members}
    if hashlib.sha256(files["manifest.json"]).hexdigest() != index["bundle_sha256"]:
        raise ValueError("bundle identity mismatch")
    manifest = json.loads(files["manifest.json"])
    expected = {"manifest.json", "protocol.json", "corridor-validation.json"}
    expected.update(c["model"] for c in manifest["cases"])
    if set(files) != expected:
        raise ValueError("portable evidence member set mismatch")
    for name, value in files.items():
        if name != "manifest.json" and hashlib.sha256(value).hexdigest() != manifest["files"][name]:
            raise ValueError("bundle member checksum mismatch")
    record = json.loads(files["corridor-validation.json"])
    if not record["candidate_frozen"] or record["test_outputs_accessed_during_validation"]:
        raise ValueError("candidate not frozen without test selection")
    candidate = next(c for c in manifest["cases"] if c["arm"] == "rewrite_corridor")
    if candidate["sha256"] != record["candidate_sha256"]:
        raise ValueError("corridor candidate identity mismatch")
    protocol = record["protocol"]
    if set(record["validation"]) != set(protocol["conditions"]):
        raise ValueError("missing validation condition")
    for scores in record["validation"].values():
        for score in scores.values():
            verify_scores(score)
        if not all(
            quality(scores["corridor"], scores[base], protocol["quality"])
            for base in ("fp32", "proposal")
        ):
            raise ValueError("corridor quality gate failed")
    if set(record["host_timing"]) != {c["id"] for c in manifest["cases"]}:
        raise ValueError("missing timing arm")
    for rounds in record["host_timing"].values():
        values = verify_timing(rounds, protocol["host_timing"]["repeats"])
        if len(values) != protocol["host_timing"]["rounds"]:
            raise ValueError("missing timing round")
    return {
        "verified": True,
        "graphs": len(manifest["cases"]),
        "conditions": len(record["validation"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(verify(p.parse_args().folder)))
