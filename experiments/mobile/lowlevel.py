"""Broad, frozen validation-only graph and CPU runtime audit."""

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
from refine import conditions, quantize

from kerneloom.calibration import select
from kerneloom.contracts import Dataset, disjoint, inspect_model, output_directory, session
from kerneloom.rewrites import (
    equalize_conv_channels,
    global_average_pool,
    lift_conv1d,
    pointwise_to_matmul,
)

ROOT = Path(__file__).resolve().parent


def transform(source, output, kind):
    if kind == "direct":
        shutil.copyfile(source, output)
        return {"method": "direct"}
    if kind.startswith("equalize_lift"):
        intermediate = output.with_suffix(".equalized.onnx")
        metadata = equalize_conv_channels(source, intermediate)
        try:
            lifted = lift_conv1d(intermediate, output, axis=2 if kind.endswith("h") else 3)
        finally:
            intermediate.unlink(missing_ok=True)
        return {"equalization": metadata, "layout": lifted}
    return {
        "lift_h": lambda: lift_conv1d(source, output, axis=2),
        "lift_w": lambda: lift_conv1d(source, output, axis=3),
        "global_pool": lambda: global_average_pool(source, output),
        "pointwise": lambda: pointwise_to_matmul(source, output),
        "equalize": lambda: equalize_conv_channels(source, output),
    }[kind]()


def logits(runner, binding, x):
    values = np.concatenate([runner.run(None, {binding: a})[0] for a in x])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite output")
    return values


def timed(call, warmup, repeats):
    raw = []
    for _ in range(warmup):
        call()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        raw.append((time.perf_counter_ns() - start) / 1e6)
    return {"p50_ms": float(np.median(raw)), "p95_ms": float(np.percentile(raw, 95)), "raw_ms": raw}


def runtime_audit(dest, chosen, binding, x, protocol):
    """Same settings grid for direct and proposed, including output preallocation."""
    rows = []
    expected = {r["id"]: session(dest / r["model"]).run(None, {binding: x})[0] for r in chosen}
    for candidate in chosen:
        for threads in protocol["threads"]:
            for memory in protocol["memory"]:
                for io in protocol["io"]:
                    rows.append(
                        {
                            "candidate": candidate["id"],
                            "threads": threads,
                            "memory": memory,
                            "io": io,
                            "rounds": [],
                        }
                    )
    rng = random.Random(20261205)
    paths = {r["id"]: dest / r["model"] for r in chosen}
    for _ in range(protocol["rounds"]):
        order = list(rows)
        rng.shuffle(order)
        for row in order:
            options = ort.SessionOptions()
            options.intra_op_num_threads = row["threads"]
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_cpu_mem_arena = row["memory"] != "no_arena"
            options.enable_mem_pattern = row["memory"] != "no_pattern"
            options.add_session_config_entry(
                "session.intra_op.allow_spinning", protocol["spinning"]
            )
            runner = ort.InferenceSession(
                str(paths[row["candidate"]]), options, providers=["CPUExecutionProvider"]
            )
            feed = {binding: x}
            normal = runner.run(None, feed)[0]
            np.testing.assert_allclose(normal, expected[row["candidate"]], atol=1e-4, rtol=1e-4)
            if row["io"] == "prebound":
                binding_obj = runner.io_binding()
                input_value = ort.OrtValue.ortvalue_from_numpy(x)
                output_array = np.empty_like(normal)
                output_value = ort.OrtValue.ortvalue_from_numpy(output_array)
                binding_obj.bind_ortvalue_input(binding, input_value)
                binding_obj.bind_ortvalue_output(runner.get_outputs()[0].name, output_value)
                call = lambda r=runner, b=binding_obj: r.run_with_iobinding(b)
                call()
                np.testing.assert_allclose(output_array, normal, atol=1e-5, rtol=1e-5)
            else:
                call = lambda r=runner, f=feed: r.run(None, f)
            row["rounds"].append(timed(call, protocol["warmup"], protocol["repeats"]))
            del call
            if row["io"] == "prebound":
                del binding_obj, input_value, output_value
            del runner
    for row in rows:
        row["median_p50_ms"] = float(np.median([r["p50_ms"] for r in row["rounds"]]))
    return {
        "protocol": protocol,
        "rows": rows,
        "scope": "Host CPU only. Same fixed input and settings grid for both arms. Prebound output avoids repeated allocation but is available to direct ORT too. No application throughput, energy or measured peak-RAM claim. No graph reselection.",
    }


def run(source, out):
    protocol_path = ROOT / "lowlevel/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    training = json.loads((source / "training-summary.json").read_text())
    known = {m["name"]: m for m in training["models"]}
    with output_directory(out) as dest:
        report = {
            "version": 1,
            "dataset": training["dataset"],
            "protocol": protocol,
            "protocol_sha256": digest(protocol_path),
            "environment": {"ort": ort.__version__, **environment()},
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "test_outputs_accessed": False,
            "models": [],
        }
        for name in protocol["models"]:
            source_model = source / name / "reference.onnx"
            assert digest(source_model) == known[name]["sha256"]
            spec = inspect_model(source_model)
            binding = next(iter(spec["inputs"]))
            cal = Dataset(source / "calibration.json", spec["inputs"])
            val = Dataset(source / "validation.json", spec["inputs"])
            disjoint(cal, val)
            indices = select(cal, protocol["calibration_count"], protocol["seed"])
            arrays = conditions(val.arrays[binding], protocol["seed"])
            labels = json.loads((source / "validation-labels.json").read_text())["labels"]
            y = [labels[s["id"]][0] for s in val.samples]
            classes = next(iter(spec["outputs"].values()))["shape"][-1]
            ref_runner = session(source_model)
            reference = {c: logits(ref_runner, binding, x) for c, x in arrays.items()}
            del ref_runner
            folder = dest / name
            folder.mkdir()
            rows = []
            record = {
                "name": name,
                "reference_sha256": digest(source_model),
                "calibration_ids": [cal.samples[i]["id"] for i in indices],
                "validation_ids": [s["id"] for s in val.samples],
                "candidates": rows,
            }
            report["models"].append(record)
            for kind in protocol["transforms"]:
                base = folder / (kind + ".onnx")
                metadata = None
                error = None
                try:
                    metadata = transform(source_model, base, kind)
                    base_runner = session(base)
                    for c, x in arrays.items():
                        np.testing.assert_allclose(
                            logits(base_runner, binding, x), reference[c], **protocol["equivalence"]
                        )
                    del base_runner
                except Exception as exc:  # noqa: BLE001 - preserve each failed experiment
                    error = f"{type(exc).__name__}: {exc}"
                recipes = (
                    protocol["direct_recipes"] if kind == "direct" else protocol["rewrite_recipes"]
                )
                for recipe in recipes:
                    path = folder / f"{kind}-{recipe}.onnx"
                    row = {
                        "id": f"{kind}-{recipe}",
                        "transform": kind,
                        "recipe": recipe,
                        "factor": 1,
                        "status": "failed",
                        "round_p50_ms": [],
                        "metadata": metadata,
                    }
                    rows.append(row)
                    started = time.perf_counter()
                    try:
                        if error:
                            raise ValueError(error)
                        quantize(base, path, recipe, cal, indices)
                        runner = session(path)
                        scores = {}
                        for c, x in arrays.items():
                            values = logits(runner, binding, x)
                            scores[c] = metrics(y, values.argmax(1).tolist(), classes)
                        del runner
                        row.update(
                            status="ok",
                            model=str(path.relative_to(dest)),
                            sha256=digest(path),
                            size_bytes=path.stat().st_size,
                            validation=scores,
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve each failed experiment
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    row["build_evaluate_seconds"] = time.perf_counter() - started
                    write(dest / "validation-search.json", report)
            baseline = next(r for r in rows if r["id"] == "direct-fp32")
            assert baseline["status"] == "ok"
            for row in rows:
                row["quality_vs_fp32"] = row["status"] == "ok" and all(
                    quality(row["validation"][c], baseline["validation"][c], protocol["quality"])
                    for c in protocol["conditions"]
                )
            # Time every successfully built graph, including quality failures; selection still gates.
            active = [r for r in rows if r["status"] == "ok"]
            rng = random.Random(protocol["seed"])
            timing = protocol["host_timing"]
            x = arrays["clean"][0]
            for _ in range(timing["rounds"]):
                order = list(active)
                rng.shuffle(order)
                for row in order:
                    runner = session(dest / row["model"])
                    feed = {binding: x}
                    measurement = timed(
                        lambda r=runner, f=feed: r.run(None, f), timing["warmup"], timing["repeats"]
                    )
                    row.setdefault("timing", []).append(measurement)
                    row["round_p50_ms"].append(measurement["p50_ms"])
                    del runner
            for row in active:
                row["host_median_p50_ms"] = float(np.median(row["round_p50_ms"]))
            eligible = [r for r in active if r["quality_vs_fp32"]]
            direct = [r for r in eligible if r["transform"] == "direct"]
            if direct:
                chosen = min(direct, key=lambda r: (r["host_median_p50_ms"], r["id"]))
                record["selected_direct"] = chosen["id"]
                for row in eligible:
                    row["quality_vs_selected_direct"] = all(
                        quality(row["validation"][c], chosen["validation"][c], protocol["quality"])
                        for c in protocol["conditions"]
                    )
                proposed = [
                    r
                    for r in eligible
                    if r["transform"] != "direct" and r["quality_vs_selected_direct"]
                ]
                if proposed:
                    winner = min(proposed, key=lambda r: (r["host_median_p50_ms"], r["id"]))
                    record["selected_rewrite"] = winner["id"]
                    record["screening_speed_ratio"] = (
                        chosen["host_median_p50_ms"] / winner["host_median_p50_ms"]
                    )
                    audit = runtime_audit(
                        dest, [chosen, winner], binding, x, protocol["runtime_audit"]
                    )
                    audit_path = folder / "runtime-audit.json"
                    write(audit_path, audit)
                    record["runtime_audit"] = {
                        "file": str(audit_path.relative_to(dest)),
                        "sha256": digest(audit_path),
                    }
            record["selection_frozen"] = True
            write(dest / "validation-search.json", report)
            print(
                name,
                "direct",
                record.get("selected_direct"),
                "rewrite",
                record.get("selected_rewrite"),
                "ratio",
                record.get("screening_speed_ratio"),
                flush=True,
            )
        report["selection_frozen"] = True
        write(dest / "validation-search.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.out)
