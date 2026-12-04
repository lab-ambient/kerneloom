"""Generate and screen temporal-tail candidates using calibration/validation only."""

import argparse
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import digest, environment, metrics, quality, write
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from kerneloom.calibration import select
from kerneloom.contracts import Dataset, disjoint, inspect_model, output_directory, session
from kerneloom.temporal import thin_temporal_tail

ROOT = Path(__file__).resolve().parent


class Reader(CalibrationDataReader):
    def __init__(self, data, indices):
        self.iterator = iter(data.feed(i) for i in indices)

    def get_next(self):
        return next(self.iterator, None)


def quantize(source, out, recipe, calibration, indices):
    if recipe == "fp32":
        shutil.copyfile(source, out)
    elif recipe == "dynamic_int8":
        quantize_dynamic(
            source,
            out,
            weight_type=QuantType.QInt8,
            reduce_range=True,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
    else:
        u8activation = "u8s8" in recipe or "u8u8" in recipe
        u8weight = "u8u8" in recipe
        method = (
            CalibrationMethod.Entropy
            if "entropy" in recipe
            else CalibrationMethod.Percentile
            if "percentile" in recipe
            else CalibrationMethod.MinMax
        )
        quantize_static(
            source,
            out,
            Reader(calibration, indices),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8 if u8activation else QuantType.QInt8,
            weight_type=QuantType.QUInt8 if u8weight else QuantType.QInt8,
            per_channel=True,
            reduce_range="u8s8" in recipe,
            calibrate_method=method,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"] if recipe.endswith("conv") else None,
            extra_options={"CalibPercentile": 99.99} if "percentile" in recipe else {},
        )


def conditions(x, seed):
    rng = np.random.default_rng(seed)
    missing = x.copy()
    missing[:, :, 0, :] = 0
    return {
        "clean": x,
        "noise_sigma_0.03": x + rng.normal(0, 0.03, x.shape).astype("f4"),
        "gain_1.05": (x * 1.05).astype("f4"),
        "first_channel_mean_imputed": missing,
    }


def run(source, out):
    protocol = json.loads((ROOT / "refinement/protocol.json").read_text())
    train = json.loads((source / "training-summary.json").read_text())
    known = {m["name"]: m for m in train["models"]}
    with output_directory(out) as dest:
        report = {
            "version": 1,
            "dataset": train["dataset"],
            "protocol": protocol,
            "protocol_sha256": digest(ROOT / "refinement/protocol.json"),
            "environment": {"ort": ort.__version__, **environment()},
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "test_outputs_accessed": False,
            "models": [],
        }
        for name in protocol["models"]:
            reference = source / name / "reference.onnx"
            if digest(reference) != known[name]["sha256"]:
                raise ValueError("frozen model hash mismatch")
            spec = inspect_model(reference)
            cal = Dataset(source / "calibration.json", spec["inputs"])
            val = Dataset(source / "validation.json", spec["inputs"])
            disjoint(cal, val)
            indices = select(cal, protocol["calibration_count"], protocol["seed"])
            binding = next(iter(spec["inputs"]))
            arrays = conditions(val.arrays[binding], protocol["seed"])
            labels = json.loads((source / "validation-labels.json").read_text())["labels"]
            y = [labels[s["id"]][0] for s in val.samples]
            classes = next(iter(spec["outputs"].values()))["shape"][-1]
            folder = dest / name
            folder.mkdir()
            rows = []
            model_record = {
                "name": name,
                "reference_sha256": digest(reference),
                "calibration_ids": [cal.samples[i]["id"] for i in indices],
                "validation_ids": [s["id"] for s in val.samples],
                "candidates": rows,
            }
            report["models"].append(model_record)
            for factor in protocol["temporal_factors"]:
                base = folder / f"factor-{factor}.onnx"
                transform = None
                if factor == 1:
                    shutil.copyfile(reference, base)
                else:
                    transform = thin_temporal_tail(reference, base, factor=factor)
                for recipe in protocol["recipes"]:
                    path = folder / f"factor-{factor}-{recipe}.onnx"
                    row = {
                        "id": f"factor-{factor}-{recipe}",
                        "factor": factor,
                        "recipe": recipe,
                        "transform": transform,
                        "status": "failed",
                        "round_p50_ms": [],
                    }
                    rows.append(row)
                    started = time.perf_counter()
                    try:
                        quantize(base, path, recipe, cal, indices)
                        inspect_model(path)
                        runner = session(path)
                        scores = {}
                        for condition, x in arrays.items():
                            logits = np.concatenate([runner.run(None, {binding: a})[0] for a in x])
                            if not np.isfinite(logits).all():
                                raise ValueError("nonfinite validation output")
                            scores[condition] = metrics(y, logits.argmax(1).tolist(), classes)
                        row.update(
                            status="ok",
                            model=str(path.relative_to(dest)),
                            sha256=digest(path),
                            size_bytes=path.stat().st_size,
                            validation=scores,
                        )
                        del runner
                    except Exception as error:  # noqa: BLE001 - retain every recipe outcome
                        row["error"] = f"{type(error).__name__}: {error}"
                    row["build_and_evaluation_seconds"] = time.perf_counter() - started
                    write(dest / "validation-search.json", report)
            original = next(r for r in rows if r["factor"] == 1 and r["recipe"] == "fp32")
            if original["status"] != "ok":
                raise ValueError("FP32 validation reference failed")
            for row in rows:
                row["quality_vs_fp32"] = row["status"] == "ok" and all(
                    quality(row["validation"][c], original["validation"][c], protocol["quality"])
                    for c in protocol["conditions"]
                )
            timing = protocol["host_timing"]
            active = [r for r in rows if r["quality_vs_fp32"]]
            rng = random.Random(protocol["seed"])
            for _ in range(timing["rounds"]):
                rng.shuffle(active)
                for row in active:
                    runner = session(dest / row["model"])
                    latencies = []
                    for i in range(-timing["warmup"], timing["repeats"]):
                        feed = {binding: arrays["clean"][max(i, 0) % len(y)]}
                        start = time.perf_counter_ns()
                        runner.run(None, feed)
                        if i >= 0:
                            latencies.append((time.perf_counter_ns() - start) / 1e6)
                    row["round_p50_ms"].append(float(np.median(latencies)))
                    del runner
            for row in active:
                row["host_median_p50_ms"] = float(np.median(row["round_p50_ms"]))
            direct = [r for r in active if r["factor"] == 1]
            if direct:
                selected = min(direct, key=lambda r: (r["host_median_p50_ms"], r["id"]))
                model_record["selected_direct"] = selected["id"]
                for row in active:
                    row["quality_vs_selected_direct"] = all(
                        quality(
                            row["validation"][c], selected["validation"][c], protocol["quality"]
                        )
                        for c in protocol["conditions"]
                    )
                candidates = [
                    r for r in active if r["factor"] > 1 and r["quality_vs_selected_direct"]
                ]
                model_record["selected_temporal"] = (
                    min(candidates, key=lambda r: (r["host_median_p50_ms"], r["id"]))["id"]
                    if candidates
                    else None
                )
            write(dest / "validation-search.json", report)
        report["selection_frozen"] = True
        write(dest / "validation-search.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.out)
    print(
        json.dumps(
            {
                "dataset": result["dataset"],
                "models": [
                    {
                        "name": m["name"],
                        "direct": m.get("selected_direct"),
                        "temporal": m.get("selected_temporal"),
                    }
                    for m in result["models"]
                ],
                "test_outputs_accessed": False,
            }
        )
    )
