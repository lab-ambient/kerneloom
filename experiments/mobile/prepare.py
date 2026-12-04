"""Generate the fixed recipe matrix and binary APK/cloud bundle from frozen splits."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import digest, environment, write
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from kerneloom.calibration import select
from kerneloom.contracts import Dataset, disjoint, inspect_model, output_directory, session
from kerneloom.factorization import factorize

ROOT = Path(__file__).resolve().parent


class Reader(CalibrationDataReader):
    def __init__(self, data, indices):
        self.iterator = iter(data.feed(i) for i in indices)

    def get_next(self):
        return next(self.iterator, None)


def build(source, out, models=None, limit=None):
    source = Path(source)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    train = json.loads((source / "training-summary.json").read_text())
    names = models or protocol["models"]
    known = {m["name"]: m for m in train["models"]}
    if not names or len(names) != len(set(names)) or not set(names) <= set(known):
        raise ValueError("unknown or duplicate model selection")
    spec = inspect_model(source / names[0] / "reference.onnx")
    data = {
        s: Dataset(source / f"{s}.json", spec["inputs"])
        for s in ("calibration", "validation", "test")
    }
    for a, b in [("calibration", "validation"), ("calibration", "test"), ("validation", "test")]:
        disjoint(data[a], data[b])
    binding = next(iter(spec["inputs"]))
    indices = select(data["calibration"], protocol["calibration_count"], protocol["seed"])
    with output_directory(out) as root:
        obj = {
            "version": 1,
            "dataset": train["dataset"],
            "protocol": protocol,
            "protocol_sha256": digest(ROOT / "protocol.json"),
            "shape": spec["inputs"][binding]["shape"],
            "build_environment": {"ort": ort.__version__, **environment()},
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "smoke_only": limit is not None,
            "data": {},
            "cases": [],
            "files": {},
            "calibration_ids": [data["calibration"].samples[i]["id"] for i in indices],
            "attribution": "UCI HAR DOI 10.24432/C54S4K / DSADS DOI 10.24432/C5C59F, CC BY 4.0; training-normalized windows. Original model weights Apache-2.0.",
        }
        for split in ("validation", "test"):
            count = min(len(data[split].samples), limit or 10000)
            labels = json.loads((source / f"{split}-labels.json").read_text())
            # The source contract stores labels in sample order.
            labels = [labels["labels"][s["id"]][0] for s in data[split].samples]
            rel = f"data/{split}.f32"
            (root / "data").mkdir(exist_ok=True)
            data[split].arrays[binding][:count].astype("<f4").tofile(root / rel)
            obj["data"][split] = {
                "file": rel,
                "count": count,
                "labels": labels[:count],
                "sample_ids": [s["id"] for s in data[split].samples[:count]],
            }
        # Generate every graph before opening held-out outputs. No test-driven candidate tuning.
        for name in names:
            reference = source / name / "reference.onnx"
            if digest(reference) != known[name]["sha256"]:
                raise ValueError("checkpoint hash mismatch")
            for arm in protocol["arms"]:
                ident = f"{name}--{arm}"
                dest = root / "models" / f"{ident}.onnx"
                dest.parent.mkdir(exist_ok=True)
                case = {
                    "id": ident,
                    "model_name": name,
                    "arm": arm,
                    "status": "failed",
                    "reference_sha256": digest(reference),
                }
                started = time.perf_counter()
                try:
                    if arm == "fp32":
                        shutil.copyfile(reference, dest)
                    elif arm in ("svd_fp32", "weighted_fp32"):
                        case["factorization"] = factorize(
                            reference,
                            source / "calibration.json",
                            dest,
                            energy=protocol["factorization_energy"],
                            method="svd" if arm.startswith("svd") else "weighted",
                            count=protocol["calibration_count"],
                            seed=protocol["seed"],
                        )
                    else:
                        model = (
                            root / "models" / f"{name}--weighted_fp32.onnx"
                            if arm.startswith("weighted")
                            else reference
                        )
                        if "dynamic" in arm:
                            quantize_dynamic(
                                model,
                                dest,
                                weight_type=QuantType.QInt8,
                                reduce_range=protocol["quantization"]["reduce_range"],
                                op_types_to_quantize=["MatMul", "Gemm"],
                            )
                        else:
                            quantize_static(
                                model,
                                dest,
                                Reader(data["calibration"], indices),
                                quant_format=QuantFormat.QDQ,
                                activation_type=QuantType.QUInt8,
                                weight_type=QuantType.QInt8,
                                reduce_range=protocol["quantization"]["reduce_range"],
                                per_channel=True,
                                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                            )
                    info = inspect_model(dest)
                    case.update(
                        status="ready",
                        model=str(dest.relative_to(root)),
                        sha256=digest(dest),
                        size_bytes=dest.stat().st_size,
                        input=binding,
                        output=next(iter(info["outputs"])),
                        shape=obj["shape"],
                        classes=next(iter(info["outputs"].values()))["shape"][-1],
                    )
                except Exception as error:  # noqa: BLE001 - retain per-candidate/network failures
                    case["error"] = f"{type(error).__name__}: {error}"
                    dest.unlink(missing_ok=True)
                case["build_seconds"] = time.perf_counter() - started
                obj["cases"].append(case)
        for case in obj["cases"]:
            if case["status"] != "ready":
                continue
            try:
                runner = session(root / case["model"])
                for split in ("validation", "test"):
                    count = obj["data"][split]["count"]
                    logits = np.stack(
                        [runner.run(None, data[split].feed(i))[0][0] for i in range(count)]
                    )
                    if logits.shape != (count, case["classes"]) or not np.isfinite(logits).all():
                        raise ValueError("invalid logits")
                    rel = f"data/{case['id']}-{split}.f32"
                    logits.astype("<f4").tofile(root / rel)
                    case[f"{split}_expected"] = rel
            except Exception as error:  # noqa: BLE001 - retain per-candidate/network failures
                case.update(status="failed", error=f"{type(error).__name__}: {error}")
        for file in sorted(root.rglob("*")):
            if file.is_file():
                obj["files"][str(file.relative_to(root))] = digest(file)
        write(root / "manifest.json", obj)
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+")
    p.add_argument("--smoke-limit", type=int)
    a = p.parse_args()
    if a.smoke_limit is not None and not 1 <= a.smoke_limit <= 10000:
        p.error("smoke limit must be 1..10000")
    obj = build(a.source, a.out, a.models, a.smoke_limit)
    print(
        json.dumps(
            {
                "bundle": str(a.out),
                "ready": sum(c["status"] == "ready" for c in obj["cases"]),
                "total": len(obj["cases"]),
                "smoke_only": obj["smoke_only"],
            }
        )
    )


if __name__ == "__main__":
    main()
