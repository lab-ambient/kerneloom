"""Matched direct/candidate backend confirmation, with separate host and bound timings."""

import platform
import random
import time
from dataclasses import asdict

import numpy as np
import onnxruntime as ort

from .backends import BackendConfig, BackendRunner
from .contracts import (
    ContractError,
    Dataset,
    inspect_model,
    output_directory,
    session,
    sha256,
    write_json,
)
from .metrics import fidelity, outputs
from .tasks import classification


def no_task_loss(task):
    pairs = [task, *task["by_condition"].values()]
    return all(
        pair["candidate"][metric] >= pair["reference"][metric]
        for pair in pairs
        for metric in ("accuracy", "macro_f1")
    )


def timing_summary(rounds):
    medians = [float(np.median(r["samples_ms"])) for r in rounds]
    return {
        "round_p50_ms": medians,
        "p50_ms": float(np.median(medians)),
        "p95_ms": float(np.median([np.percentile(r["samples_ms"], 95) for r in rounds])),
        "p99_ms": float(np.median([np.percentile(r["samples_ms"], 99) for r in rounds])),
        "max_ms": float(max(max(r["samples_ms"]) for r in rounds)),
    }


def compare_backends(
    reference,
    candidate,
    manifest,
    out,
    configs=None,
    *,
    labels=None,
    classification_output=None,
    rounds=5,
    warmup=50,
    repeats=300,
    seed=1729,
):
    if (labels is None) != (classification_output is None):
        raise ContractError("provide both labels and classification_output")
    for name, value, lo, hi in (
        ("rounds", rounds, 3, 30),
        ("warmup", warmup, 1, 10000),
        ("repeats", repeats, 10, 100000),
        ("seed", seed, 0, 2**32 - 1),
    ):
        if type(value) is not int or not lo <= value <= hi:
            raise ContractError(f"invalid benchmark {name}")
    configs = [BackendConfig()] if configs is None else configs
    if not isinstance(configs, list) or not 1 <= len(configs) <= 16:
        raise ContractError("provide 1..16 backend configurations")
    for config in configs:
        if not isinstance(config, BackendConfig):
            raise ContractError("configs must contain BackendConfig instances")
        config.validate()
    ref_info, cand_info = inspect_model(reference), inspect_model(candidate)
    if any(ref_info[k] != cand_info[k] for k in ("inputs", "outputs")):
        raise ContractError("reference/candidate external contracts differ")
    data = Dataset(manifest, ref_info["inputs"])
    output_bytes = sum(
        int(np.prod(s["shape"])) * np.dtype(s["dtype"]).itemsize
        for s in ref_info["outputs"].values()
    ) * len(data.samples)
    if output_bytes * 6 > 256 * 1024**2:
        raise ContractError("retained quality outputs exceed 256 MiB working-set guard")
    feeds = [data.feed(i) for i in range(len(data.samples))]
    oracle = outputs(session(reference), data)
    if labels is not None:
        # Fail invalid user labels before constructing accelerator sessions.
        classification(oracle, oracle, data.samples, labels, classification_output)
    report = {
        "version": 1,
        "kind": "matched_backend_confirmation",
        "complete": False,
        "reference": ref_info,
        "candidate": cand_info,
        "data": data.provenance,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "ort_version": ort.__version__,
            "available_providers": ort.get_available_providers(),
        },
        "protocol": {"rounds": rounds, "warmup": warmup, "repeats": repeats, "seed": seed},
        "panels": [],
        "scope": "Frozen candidate confirmation; no model/backend selection using these outcomes. Compare within the same backend/configuration and timing boundary. Vendor acceleration is also available to direct ORT. Bound timing excludes explicit input updates and output copies. Host timing includes inference transfers/output materialization, but not preprocessing, session loading or data acquisition. No energy, peak-memory or universal speed claim.",
    }
    with output_directory(out) as dest:

        def retain(name, values):
            path = dest / (name + ".npz")
            np.savez_compressed(
                path, **{key: np.stack([row[key] for row in values]) for key in ref_info["outputs"]}
            )
            return {"file": path.name, "sha256": sha256(path)}

        report["oracle_outputs"] = retain("cpu-oracle", oracle)
        for ci, config in enumerate(configs):
            panel = {"config": asdict(config), "status": "pending", "arms": {}, "comparisons": {}}
            report["panels"].append(panel)
            runners, qualities = {}, {}
            for arm, model in (("direct", reference), ("candidate", candidate)):
                item = {"status": "pending", "timing": {}, "quality": {}}
                panel["arms"][arm] = item
                try:
                    runner = BackendRunner(model, config, dest / f"p{ci}-{arm}-placement")
                    runners[arm] = runner
                    item["session_creation_ms"] = runner.load_ms
                    start = time.perf_counter_ns()
                    runner.run(feeds[0], "bound")
                    item["instrumented_first_bound_call_ms"] = (
                        time.perf_counter_ns() - start
                    ) / 1e6
                    item["placement"] = runner.finish_profile()
                    if not item["placement"]["verified"]:
                        raise ContractError("requested execution placement could not be verified")
                    item["bound_scope"] = runner.boundary
                    for mode in ("host", "bound"):
                        values = [runner.run(feed, mode) for feed in feeds]
                        qualities[arm, mode] = values
                        quality = {
                            "outputs": retain(f"p{ci}-{arm}-{mode}", values),
                            "fidelity_vs_cpu_reference": fidelity(oracle, values, data.samples),
                        }
                        if labels is not None:
                            quality["task_vs_cpu_reference"] = classification(
                                oracle, values, data.samples, labels, classification_output
                            )
                        item["quality"][mode] = quality
                        item["timing"][mode] = {"rounds": []}
                    item["status"] = "ok"
                except Exception as error:  # noqa: BLE001 - retain per-backend incompatibility
                    item.update(status="failed", error=f"{type(error).__name__}: {error}")
            rng = random.Random(seed)
            order = [
                (arm, mode)
                for arm in runners
                if panel["arms"][arm]["status"] == "ok"
                for mode in ("host", "bound")
            ]
            for round_index in range(rounds):
                rng.shuffle(order)
                for arm, mode in order:
                    item, runner = panel["arms"][arm], runners[arm]
                    if item["status"] != "ok":
                        continue
                    try:
                        for i in range(warmup):
                            runner.time_call(feeds[i % len(feeds)], mode)
                        samples = [
                            runner.time_call(feeds[i % len(feeds)], mode) for i in range(repeats)
                        ]
                        if not all(np.isfinite(v) and v > 0 for v in samples):
                            raise ContractError("invalid timing samples")
                        item["timing"][mode]["rounds"].append(
                            {"index": round_index, "samples_ms": samples}
                        )
                    except Exception as error:  # noqa: BLE001 - retain execution failures
                        item.update(status="failed", error=f"{type(error).__name__}: {error}")
            for item in panel["arms"].values():
                if item["status"] == "ok":
                    for timing in item["timing"].values():
                        timing.update(timing_summary(timing["rounds"]))
            if all(item["status"] == "ok" for item in panel["arms"].values()):
                panel["status"] = "ok"
                for mode in ("host", "bound"):
                    direct = panel["arms"]["direct"]["timing"][mode]
                    cand = panel["arms"]["candidate"]["timing"][mode]
                    separation = min(direct["round_p50_ms"]) / max(cand["round_p50_ms"])
                    comparison = {
                        "latency_reduction": 1 - cand["p50_ms"] / direct["p50_ms"],
                        "range_separation_ratio": separation,
                        "observed_zero_task_loss": None,
                        "observed_accuracy_preserving_speedup": None,
                    }
                    if labels is not None:
                        task = classification(
                            qualities["direct", mode],
                            qualities["candidate", mode],
                            data.samples,
                            labels,
                            classification_output,
                        )
                        quality_ok = no_task_loss(task) and all(
                            no_task_loss(
                                panel["arms"][arm]["quality"][mode]["task_vs_cpu_reference"]
                            )
                            for arm in ("direct", "candidate")
                        )
                        comparison.update(
                            task_vs_same_backend_direct=task,
                            observed_zero_task_loss=quality_ok,
                            observed_accuracy_preserving_speedup=quality_ok and separation > 1.05,
                        )
                    panel["comparisons"][mode] = comparison
            else:
                panel["status"] = "failed"
            runners.clear()
            runner = None
            qualities.clear()
            write_json(dest / "report.json", report)
        report["complete"] = True  # All attempts resolved, including explicit failures.
        write_json(dest / "report.json", report)
    return report
