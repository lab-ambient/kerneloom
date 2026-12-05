"""Confirm frozen corridor graphs against all three direct controls on explicit backends."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from common import digest, environment, inputs, load_bundle, safe_path, write

from kerneloom.backend_benchmark import compare_backends
from kerneloom.backends import BackendConfig
from kerneloom.contracts import output_directory


def configs_for(target):
    if target == "cpu":
        return [BackendConfig()]
    if target != "nvidia":
        raise ValueError("target must be cpu or nvidia")
    return [
        BackendConfig(backend="cuda"),
        BackendConfig(backend="cuda", cuda_conv1d_pad_to_nc1d=True),
        BackendConfig(backend="cuda_graph"),
        BackendConfig(backend="cuda_graph", cuda_conv1d_pad_to_nc1d=True),
        BackendConfig(backend="tensorrt"),
        BackendConfig(backend="tensorrt", tensorrt_fp16=True),
    ]


def run(root, out, target):
    bundle = load_bundle(root)
    cases = {c["arm"]: c for c in bundle["cases"]}
    if len(cases) != len(bundle["cases"]) or bundle["smoke_only"]:
        raise ValueError("requires one complete frozen model panel")
    candidate = cases["rewrite_corridor"]
    controls = ["fp32", "direct_dynamic_int8", "direct_static_qdq"]
    if any(cases[a]["status"] != "ready" for a in [*controls, "rewrite_corridor"]):
        raise ValueError("all frozen controls and candidate must be ready")
    configs = configs_for(target)
    with output_directory(out) as dest:
        rows, labels, arrays = [], {}, []
        for split in ("validation", "test"):
            arrays.append(inputs(root, bundle, split))
            for ident, label in zip(
                bundle["data"][split]["sample_ids"], bundle["data"][split]["labels"], strict=True
            ):
                # Explicit split conditions, not new subjects or a claimed independent cohort.
                key = split + ":" + ident
                rows.append({"id": key, "group": split, "condition": split})
                labels[key] = [label]
        data = dest / "inputs"
        data.mkdir()
        np.savez_compressed(data / "arrays.npz", **{candidate["input"]: np.concatenate(arrays)})
        write(data / "data.json", {"version": 1, "arrays": "arrays.npz", "samples": rows})
        write(data / "labels.json", {"version": 1, "labels": labels})
        protocol = {
            "environment": environment(),
            "source_bundle_sha256": digest(root / "manifest.json"),
            "target": target,
            "candidate": candidate["id"],
            "controls": controls,
            "configs": [asdict(c) for c in configs],
            "quality_windows": len(rows),
            "scope": "Both frozen splits evaluated as separate conditions. No model/backend selection. Both arms receive identical provider options. CPU and NVIDIA measurements are separate targets.",
        }
        write(dest / "protocol.json", protocol)
        all_ok = True
        for arm in controls:
            report = compare_backends(
                safe_path(root, cases[arm]["model"]),
                safe_path(root, candidate["model"]),
                data / "data.json",
                dest / arm,
                configs,
                labels=data / "labels.json",
                classification_output=candidate["output"],
                rounds=5,
                warmup=100,
                repeats=1000,
            )
            all_ok &= all(p["status"] == "ok" for p in report["panels"])
        # Input tensors are reconstructible from the pinned bundle and are not copied into results.
        (data / "arrays.npz").unlink()
        write(dest / "completion.json", {"all_backend_attempts_succeeded": all_ok})
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=["cpu", "nvidia"], default="cpu")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.bundle, args.out, args.target) else 1)
