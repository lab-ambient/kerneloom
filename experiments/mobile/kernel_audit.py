"""Instrument optimized host kernels separately from latency measurements."""

import argparse
import collections
import json
from pathlib import Path

import onnx
import onnxruntime as ort
from common import digest, environment, inputs, load_bundle, write

from kerneloom.contracts import output_directory


def run(bundle_path, out):
    bundle = load_bundle(bundle_path)
    x = inputs(bundle_path, bundle, "validation")[0]
    with output_directory(out) as dest:
        report = {
            "bundle_sha256": digest(bundle_path / "manifest.json"),
            "ort": ort.__version__,
            "environment": environment(),
            "rows": [],
            "scope": "Instrumented host-only kernel diagnostics, not uninstrumented latency or target-device profiling. Optimized graphs can contain hardware-specific operators and must not be deployed on different targets.",
        }
        for case in bundle["cases"]:
            if case["status"] != "ready":
                continue
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            optimized = dest / (case["id"] + ".optimized.onnx")
            options.optimized_model_filepath = str(optimized)
            options.enable_profiling = True
            options.profile_file_prefix = str(dest / case["id"])
            runner = ort.InferenceSession(
                str(bundle_path / case["model"]), options, providers=["CPUExecutionProvider"]
            )
            for _ in range(64):
                runner.run(None, {case["input"]: x})
            profile = Path(runner.end_profiling())
            del runner
            events = json.loads(profile.read_text())
            kernel_events = [
                e for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider")
            ]
            types = collections.Counter()
            durations = collections.Counter()
            for event in kernel_events:
                key = event["args"].get("op_name", "unknown")
                types[key] += 1
                durations[key] += event.get("dur", 0)
            model = onnx.load(optimized)
            report["rows"].append(
                {
                    "id": case["id"],
                    "source_sha256": case["sha256"],
                    "optimized_file": optimized.name,
                    "optimized_sha256": digest(optimized),
                    "optimized_operator_counts": dict(
                        collections.Counter((n.domain + ":" + n.op_type) for n in model.graph.node)
                    ),
                    "profile_file": profile.name,
                    "profile_sha256": digest(profile),
                    "profile_call_count": 64,
                    "instrumented_kernel_event_counts": dict(types),
                    "instrumented_kernel_duration_sum_us": dict(durations),
                }
            )
        write(dest / "index.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.bundle, a.out)
