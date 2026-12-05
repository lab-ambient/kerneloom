"""Recompute the frozen backend matrix from retained output arrays and timing traces."""

import argparse
import json
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from common import safe_path

from kerneloom.backend_benchmark import no_task_loss, timing_summary
from kerneloom.backends import PROVIDERS
from kerneloom.contracts import read_json, sha256
from kerneloom.metrics import fidelity
from kerneloom.tasks import classification


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_floats(a, b):
    """Allow only cross-platform floating reduction roundoff, not changed task decisions."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_floats(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_floats(x, y) for x, y in zip(a, b, strict=True))
    if type(a) is float and type(b) is float:
        return bool(np.isclose(a, b, rtol=1e-10, atol=1e-12))
    return a == b


def verify(root):
    if (root / "index.json").exists():
        index = read_json(root / "index.json")
        for name, entry in index["files"].items():
            path = safe_path(root, name)
            require(
                path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"],
                "archive checksum mismatch",
            )
        with tempfile.TemporaryDirectory() as temporary:
            dest = Path(temporary)
            with tarfile.open(root / "evidence.tar.gz") as archive:
                members = archive.getmembers()
                require(sum(m.size for m in members) <= 512 * 1024**2, "archive exceeds size bound")
                for member in members:
                    require(member.isfile(), "only regular evidence files allowed")
                    safe_path(dest, member.name)
                archive.extractall(dest, filter="data")
            result = verify(dest)
            require(
                summary_from(dest) == read_json(root / "summary.json"),
                "published backend summary mismatch",
            )
            return result
    protocol = read_json(root / "protocol.json")
    samples = read_json(root / "inputs/data.json")["samples"]
    labels = root / "inputs/labels.json"
    count = 0
    for arm in protocol["controls"]:
        folder = safe_path(root, arm)
        report = read_json(folder / "report.json")
        require(
            report["complete"] and report["data"]["samples"] == len(samples),
            "backend evidence mismatch",
        )
        require(
            report["data"]["manifest_sha256"] == sha256(root / "inputs/data.json"),
            "backend evidence mismatch",
        )
        require(
            report["data"]["sample_ids"] == [s["id"] for s in samples], "backend evidence mismatch"
        )
        require(
            [p["config"] for p in report["panels"]] == protocol["configs"],
            "backend evidence mismatch",
        )

        def load(entry, folder=folder, report=report):
            path = safe_path(folder, entry["file"])
            require(sha256(path) == entry["sha256"], "output checksum mismatch")
            with np.load(path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            require(set(arrays) == set(report["reference"]["outputs"]), "backend evidence mismatch")
            require(
                all(len(a) == len(samples) and np.isfinite(a).all() for a in arrays.values()),
                "backend evidence mismatch",
            )
            return [{k: a[i] for (k, a) in arrays.items()} for i in range(len(samples))]

        oracle = load(report["oracle_outputs"])
        for panel in report["panels"]:
            values = {}
            for role, record in panel["arms"].items():
                if record["status"] != "ok":
                    require(
                        panel["status"] == "failed" and (not panel["comparisons"]),
                        "backend evidence mismatch",
                    )
                    continue
                events = read_json(safe_path(folder, record["placement"]["profile_file"]))
                providers = {
                    e["args"]["provider"]
                    for e in events
                    if e.get("cat") == "Node" and e.get("args", {}).get("provider")
                }
                counts = dict(
                    Counter(
                        e["args"]["provider"]
                        for e in events
                        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
                    )
                )
                requested = PROVIDERS[panel["config"]["backend"]]
                allowed = {requested}
                if panel["config"]["backend"] == "tensorrt":
                    allowed.add("CUDAExecutionProvider")
                require(
                    counts == record["placement"]["kernel_event_counts"],
                    "kernel placement counts mismatch",
                )
                require(
                    requested in providers
                    and allowed == set(record["placement"]["allowed_providers"]),
                    "requested provider not observed",
                )
                require(
                    providers and providers <= set(record["placement"]["allowed_providers"]),
                    "backend evidence mismatch",
                )
                require(record["placement"]["verified"], "backend evidence mismatch")
                for mode, quality in record["quality"].items():
                    raw = load(quality["outputs"])
                    values[role, mode] = raw
                    require(
                        same_floats(
                            fidelity(oracle, raw, samples), quality["fidelity_vs_cpu_reference"]
                        ),
                        "backend evidence mismatch",
                    )
                    task = quality["task_vs_cpu_reference"]
                    require(
                        classification(oracle, raw, samples, labels, task["output"]) == task,
                        "backend evidence mismatch",
                    )
                    timing = record["timing"][mode]
                    rounds = timing["rounds"]
                    require(
                        len(rounds) == report["protocol"]["rounds"], "backend evidence mismatch"
                    )
                    require(
                        [r["index"] for r in rounds] == list(range(len(rounds))),
                        "backend evidence mismatch",
                    )
                    require(
                        all(
                            len(r["samples_ms"]) == report["protocol"]["repeats"]
                            and all(np.isfinite(v) and v > 0 for v in r["samples_ms"])
                            for r in rounds
                        ),
                        "backend evidence mismatch",
                    )
                    require(
                        all(timing[k] == v for (k, v) in timing_summary(rounds).items()),
                        "backend evidence mismatch",
                    )
            for mode, comparison in panel["comparisons"].items():
                direct = panel["arms"]["direct"]["timing"][mode]
                cand = panel["arms"]["candidate"]["timing"][mode]
                task = comparison["task_vs_same_backend_direct"]
                require(
                    task
                    == classification(
                        values["direct", mode],
                        values["candidate", mode],
                        samples,
                        labels,
                        task["output"],
                    ),
                    "backend evidence mismatch",
                )
                quality_ok = no_task_loss(task) and all(
                    no_task_loss(panel["arms"][role]["quality"][mode]["task_vs_cpu_reference"])
                    for role in ("direct", "candidate")
                )
                ratio = min(direct["round_p50_ms"]) / max(cand["round_p50_ms"])
                require(comparison["range_separation_ratio"] == ratio, "backend evidence mismatch")
                require(
                    comparison["latency_reduction"] == 1 - cand["p50_ms"] / direct["p50_ms"],
                    "backend evidence mismatch",
                )
                require(
                    comparison["observed_zero_task_loss"] == quality_ok, "backend evidence mismatch"
                )
                require(
                    comparison["observed_accuracy_preserving_speedup"]
                    == (quality_ok and ratio > 1.05),
                    "backend evidence mismatch",
                )
            count += 1
    return {"verified": True, "panels": count}


def summary_from(root):
    protocol = read_json(root / "protocol.json")
    records = []
    for arm in protocol["controls"]:
        report = read_json(root / arm / "report.json")
        for panel in report["panels"]:
            for mode, comparison in panel["comparisons"].items():
                records.append(
                    {
                        "direct_control": arm,
                        "mode": mode,
                        "config": panel["config"],
                        "direct_p50_ms": panel["arms"]["direct"]["timing"][mode]["p50_ms"],
                        "candidate_p50_ms": panel["arms"]["candidate"]["timing"][mode]["p50_ms"],
                        "comparison": comparison,
                    }
                )
    return {"protocol": protocol, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder)))
