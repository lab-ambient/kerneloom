"""ORT CPU reference harness. Host timing is never labeled Android hardware evidence."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import digest, environment, inputs, load_bundle, safe_path, write

from kerneloom.contracts import session


def run(root, out, smoke=False):
    bundle = load_bundle(root)
    out.mkdir(parents=True, exist_ok=False)
    protocol = bundle["protocol"]
    record = {
        "version": 1,
        "kind": "host_cpu",
        "environment": environment(),
        "ort_version": ort.__version__,
        "bundle_sha256": digest(root / "manifest.json"),
        "smoke_only": smoke or bundle["smoke_only"],
        "complete": False,
        "cases": [],
        "timing_scope": "session.run with resident normalized arrays; Python boundary; not equivalent to Android JNI timings",
        "energy_j": None,
    }
    arrays = {split: inputs(root, bundle, split) for split in ("validation", "test")}
    for case in bundle["cases"]:
        record["cases"].append(
            {
                "id": case["id"],
                "status": "pending" if case["status"] == "ready" else "failed",
                "error": case.get("error"),
                "rounds": [],
            }
        )
    by_id = {r["id"]: r for r in record["cases"]}
    active = [c for c in bundle["cases"] if c["status"] == "ready"]
    rng = random.Random(protocol["seed"])
    for round_index in range(1 if smoke else protocol["rounds"]):
        rng.shuffle(active)
        for case in active:
            item = by_id[case["id"]]
            if item["status"] in ("failed", "incompatible"):
                continue
            try:
                start = time.perf_counter()
                runner = session(safe_path(root, case["model"]))
                load_ms = (time.perf_counter() - start) * 1000
                if round_index == 0:
                    for split in ("validation", "test"):
                        x = arrays[split][:8] if smoke else arrays[split]
                        logits = np.concatenate(
                            [runner.run(None, {case["input"]: a})[0] for a in x]
                        )
                        if not np.isfinite(logits).all():
                            raise ValueError("nonfinite output")
                        expected = np.fromfile(
                            safe_path(root, case[f"{split}_expected"]), "<f4"
                        ).reshape(-1, case["classes"])[: len(x)]
                        item[split] = {
                            "count": len(x),
                            "predictions": logits.argmax(1).tolist(),
                            "host_max_abs_error": float(np.max(np.abs(logits - expected))),
                            "host_tolerance_mismatches": int(
                                (np.abs(logits - expected) > 1e-3 + 1e-3 * np.abs(expected)).sum()
                            ),
                        }
                if any(item[s]["host_tolerance_mismatches"] for s in ("validation", "test")):
                    item.update(
                        status="incompatible",
                        error="Host output parity failed at atol=rtol=0.001; candidate excluded from deployment selection",
                    )
                    del runner
                    write(out / "results.json", record)
                    continue
                samples = []
                for i in range(
                    -(2 if smoke else protocol["warmup"]), 5 if smoke else protocol["repeats"]
                ):
                    feed = {
                        case["input"]: arrays["validation"][max(i, 0) % len(arrays["validation"])]
                    }
                    start = time.perf_counter_ns()
                    runner.run(None, feed)
                    if i >= 0:
                        samples.append((time.perf_counter_ns() - start) / 1e6)
                item["rounds"].append(
                    {"index": round_index, "load_ms": load_ms, "samples_ms": samples}
                )
                item["status"] = "ok"
                del runner
            except Exception as error:  # noqa: BLE001 - retain per-candidate/network failures
                item.update(status="failed", error=f"{type(error).__name__}: {error}")
            write(out / "results.json", record)
    record["complete"] = True
    write(out / "results.json", record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    obj = run(a.bundle, a.out, a.smoke)
    print(
        json.dumps({"cases": len(obj["cases"]), "kind": obj["kind"], "complete": obj["complete"]})
    )
