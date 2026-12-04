"""Prospective subject-held-out deployment study. Run from the repository root."""

import argparse
import hashlib
import io
import json
import platform
import resource
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sklearn
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kerneloom.calibration import Reader, select
from kerneloom.contracts import Dataset, disjoint, inspect_model, session, sha256, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
CHECKSUM = "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"


def load_data(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "dsads.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read(180 * 1024**2)
        if hashlib.sha256(payload).hexdigest() != CHECKSUM:
            raise ValueError("archive checksum mismatch")
        archive.write_bytes(payload)
    if sha256(archive) != CHECKSUM:
        raise ValueError("cached archive checksum mismatch")
    features, labels, subjects, ids = [], [], [], []
    with zipfile.ZipFile(archive) as z:
        for activity in range(1, 20):
            for subject in range(1, 9):
                for segment in range(1, 61):
                    name = f"data/a{activity:02d}/p{subject}/s{segment:02d}.txt"
                    x = np.loadtxt(io.BytesIO(z.read(name)), delimiter=",", dtype=np.float64)
                    if x.shape != (125, 45) or not np.isfinite(x).all():
                        raise ValueError("unexpected raw window")
                    features.append(
                        np.concatenate(
                            [x.mean(0), x.std(0), x.min(0), x.max(0), np.sqrt((x * x).mean(0))]
                        )
                    )
                    labels.append(activity - 1)
                    subjects.append(subject)
                    ids.append(f"subject-{subject}-activity-{activity}-segment-{segment}")
    return (
        np.asarray(features, np.float32),
        np.asarray(labels),
        np.asarray(subjects),
        np.asarray(ids),
    )


def export(model, path):
    nodes, tensors = [], []
    source = "features"
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
        tensors += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [
            helper.make_node("MatMul", [source, f"w{i}"], [f"mm{i}"], name=f"linear{i}"),
            helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"add{i}"], name=f"bias{i}"),
        ]
        source = f"add{i}"
        if i < len(model.coefs_) - 1:
            nodes.append(helper.make_node("Relu", [source], [f"relu{i}"], name=f"relu{i}"))
            source = f"relu{i}"
    nodes.append(helper.make_node("Softmax", [source], ["values"], axis=1, name="probabilities"))
    tensors.append(numpy_helper.from_array(np.array([True]), "valid"))
    graph = helper.make_graph(
        nodes,
        "dsads-mlp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 225])],
        [
            helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 19]),
            helper.make_tensor_value_info("valid", TensorProto.BOOL, [1]),
        ],
        initializer=tensors,
    )
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(result)
    onnx.save(result, path)


def manifest(root, split, x, y, subjects, ids):
    np.savez(root / f"{split}.npz", features=x[:, None, :])
    write_json(
        root / f"{split}.json",
        {
            "version": 1,
            "arrays": f"{split}.npz",
            "samples": [
                {"id": str(key), "group": f"subject-{subject}", "condition": f"activity-{label}"}
                for key, subject, label in zip(ids, subjects, y, strict=True)
            ],
        },
    )
    write_json(
        root / f"{split}-labels.json",
        {
            "version": 1,
            "labels": {str(key): [int(label)] for key, label in zip(ids, y, strict=True)},
        },
    )
    return root / f"{split}.json"


def peak_bytes():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v if sys.platform == "darwin" else v * 1024)


def worker(graph, inputs, destination):
    x = np.load(inputs, allow_pickle=False)
    before = peak_bytes()
    sess = session(graph, threads=1)
    after_load = peak_bytes()
    rounds = []
    for _ in range(5):
        for i in range(100):
            sess.run(["values"], {"features": x[i : i + 1]})
        durations = []
        for i in range(1000):
            feed = {"features": x[i : i + 1]}
            start = time.perf_counter_ns()
            sess.run(["values"], feed)
            durations.append((time.perf_counter_ns() - start) / 1e6)
        rounds.append(
            {"p50_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95))}
        )
    write_json(
        destination,
        {
            "rounds": rounds,
            "p50_ms": float(np.median([r["p50_ms"] for r in rounds])),
            "p95_ms": float(np.median([r["p95_ms"] for r in rounds])),
            "process_peak_rss_bytes": peak_bytes(),
            "pre_session_peak_rss_bytes": before,
            "post_load_peak_rss_bytes": after_load,
            "rss_scope": "whole fresh Python process including imports, inputs, session, allocations; not model-only RAM; peak differences may be zero or noisy",
        },
    )


def compact_task(task):
    return {
        k: task[k]
        for k in (
            "reference",
            "candidate",
            "accuracy_delta",
            "macro_f1_delta",
            "prediction_agreement",
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/dsads-cache"))
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.inputs, args.out)
        return
    if args.out.exists():
        parser.error("use a fresh output directory")
    args.out.mkdir(parents=True)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    print("Reading and featurizing 9,120 verified sensor windows", flush=True)
    x, y, subjects, ids = load_data(args.cache)
    masks = {
        name: np.isin(subjects, protocol[f"{name}_subjects"])
        for name in ("training", "calibration", "validation", "test")
    }
    for a, left in masks.items():
        for b, right in masks.items():
            if a != b:
                assert not np.any(left & right)
    scaler = StandardScaler().fit(x[masks["training"]])
    x = scaler.transform(x).astype(np.float32)
    np.savez(args.out / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
    manifests = {
        name: manifest(args.out, name, x[mask], y[mask], subjects[mask], ids[mask])
        for name, mask in masks.items()
    }
    np.save(args.out / "test-inputs.npy", x[masks["test"]])
    output = {
        "schema_version": 1,
        "protocol": protocol,
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "dataset": {
            "url": URL,
            "sha256": CHECKSUM,
            "doi": "10.24432/C5C59F",
            "license": "CC-BY-4.0",
            "counts": {k: int(v.sum()) for k, v in masks.items()},
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "cpu": subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if sys.platform == "darwin"
            else platform.processor(),
        },
        "runs": [],
    }
    with threadpool_limits(limits=1):
        for architecture in protocol["architectures"]:
            for seed in protocol["training_seeds"]:
                name = f"mlp-{'-'.join(map(str, architecture))}-seed-{seed}"
                run = args.out / name
                run.mkdir()
                model = MLPClassifier(
                    hidden_layer_sizes=tuple(architecture),
                    max_iter=protocol["epochs"],
                    batch_size=128,
                    random_state=seed,
                    early_stopping=False,
                    tol=0,
                    n_iter_no_change=41,
                )
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as observed:
                    warnings.simplefilter("always")
                    model.fit(x[masks["training"]], y[masks["training"]])
                training_seconds = time.perf_counter() - start
                graph = run / "reference.onnx"
                export(model, graph)
                info = inspect_model(graph)
                datasets = {k: Dataset(v, info["inputs"]) for k, v in manifests.items()}
                for i, a in enumerate(datasets):
                    for b in list(datasets)[i + 1 :]:
                        disjoint(datasets[a], datasets[b])
                settings = Settings(
                    calibration_count=128,
                    seed=seed,
                    max_candidates=6,
                    repeats=1000,
                    warmup=100,
                    timing_rounds=5,
                    quality_policy="classification",
                    max_accuracy_drop=0.01,
                    max_macro_f1_drop=0.01,
                    max_class_recall_drop=0.05,
                    max_latency_ratio=1.05,
                    min_size_reduction=0.1,
                    objective="size",
                )
                print(name, "trained; selecting on subject 6, before test evaluation", flush=True)
                report = optimize(
                    graph,
                    manifests["calibration"],
                    manifests["validation"],
                    run / "optimization",
                    settings,
                    labels=args.out / "validation-labels.json",
                    classification_output="values",
                )
                # Independent direct-ORT calls, matched preprocessing and sampling.
                prepared = run / "prepared.onnx"
                quant_pre_process(graph, prepared, skip_optimization=True, skip_symbolic_shape=True)
                quantize_dynamic(
                    prepared,
                    run / "direct-dynamic.onnx",
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )
                quantize_static(
                    prepared,
                    run / "direct-static.onnx",
                    Reader(
                        datasets["calibration"],
                        select(datasets["calibration"], 128, seed, "random"),
                    ),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                )
                paths = {
                    "ort_fp32": graph,
                    "ort_dynamic": run / "direct-dynamic.onnx",
                    "ort_static": run / "direct-static.onnx",
                }
                if report["selected"]:
                    paths["kerneloom_selected"] = run / "optimization/selected.onnx"
                row = {
                    "name": name,
                    "architecture": [225, *architecture, 19],
                    "seed": seed,
                    "training_seconds": training_seconds,
                    "warnings": [str(w.message) for w in observed],
                    "selection": {k: report[k] for k in ("status", "selected", "settings")},
                    "candidates": [
                        {
                            k: c[k]
                            for k in (
                                "name",
                                "status",
                                "quality_pass",
                                "resource_pass",
                                "size_bytes",
                                "timing",
                                "fidelity",
                                "error",
                            )
                            if k in c
                        }
                        | ({"task": compact_task(c["task"])} if "task" in c else {})
                        for c in report["candidates"]
                    ],
                    "results": {},
                }
                # Test is first evaluated only after the report/selection is committed.
                test_x = x[masks["test"]]
                sklearn_prob = model.predict_proba(test_x)
                ref_session = session(graph)
                ref_prob = np.concatenate(
                    [ref_session.run(["values"], {"features": v[None]})[0] for v in test_x]
                )
                parity = float(np.abs(sklearn_prob - ref_prob).max())
                if parity > 1e-5:
                    raise ValueError(f"conversion parity failed: {parity}")
                row["conversion_max_abs_error"] = parity
                for key, path in paths.items():
                    ev = evaluate(
                        graph,
                        path,
                        manifests["test"],
                        run / "optimization" if key == "kerneloom_selected" else None,
                        labels=args.out / "test-labels.json",
                        classification_output="values",
                    )
                    row["results"][key] = {
                        "bytes": path.stat().st_size,
                        "sha256": sha256(path),
                        "task": compact_task(ev["task"]),
                        "fidelity": ev["fidelity"],
                    }
                if (
                    abs(
                        row["results"]["ort_fp32"]["task"]["candidate"]["accuracy"]
                        - accuracy_score(y[masks["test"]], sklearn_prob.argmax(1))
                    )
                    > 1e-12
                ):
                    raise ValueError("metric mismatch")
                if (
                    abs(
                        row["results"]["ort_fp32"]["task"]["candidate"]["macro_f1"]
                        - f1_score(y[masks["test"]], sklearn_prob.argmax(1), average="macro")
                    )
                    > 1e-12
                ):
                    raise ValueError("metric mismatch")
                for direct, candidate in [
                    ("ort_dynamic", "dynamic_int8"),
                    ("ort_static", "static_random"),
                ]:
                    expected = run / "optimization" / f"{candidate}.onnx"
                    row["results"][direct]["matches_kerneloom_recipe"] = (
                        expected.exists() and sha256(paths[direct]) == sha256(expected)
                    )
                for key in np.random.default_rng(seed).permutation(list(paths)):
                    dest = run / f"{key}-worker.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker",
                            str(paths[key].resolve()),
                            "--inputs",
                            str((args.out / "test-inputs.npy").resolve()),
                            "--out",
                            str(dest.resolve()),
                        ],
                        check=True,
                    )
                    row["results"][key]["isolated_measurement"] = json.loads(dest.read_text())
                row["test_quality_pass"] = None
                if report["selected"]:
                    from kerneloom.policy import quality_pass

                    selected = row["results"]["kerneloom_selected"]
                    row["test_quality_pass"] = quality_pass(
                        {"fidelity": selected["fidelity"], "task": selected["task"]}, settings
                    )
                    row["test_latency_ratio"] = (
                        selected["isolated_measurement"]["p50_ms"]
                        / row["results"]["ort_fp32"]["isolated_measurement"]["p50_ms"]
                    )
                output["runs"].append(row)
                write_json(args.out / "results.json", output)
                print(
                    json.dumps(
                        {
                            "name": name,
                            "selected": report["selected"],
                            "test_quality_pass": row["test_quality_pass"],
                            "test_latency_ratio": row.get("test_latency_ratio"),
                            "results": {
                                k: {
                                    "accuracy": v["task"]["candidate"]["accuracy"],
                                    "bytes": v["bytes"],
                                    "p50_ms": v["isolated_measurement"]["p50_ms"],
                                }
                                for k, v in row["results"].items()
                            },
                        }
                    ),
                    flush=True,
                )
    print("All declared runs complete; no held-out-driven policy changes", flush=True)


if __name__ == "__main__":
    main()
