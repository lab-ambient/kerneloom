"""Bounded, resumable Qualcomm AI Hub jobs. No credentials needed for plan generation."""

import argparse
import fcntl
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from common import digest, inputs, load_bundle, safe_path, write

BACKENDS = {
    "onnx_cpu": ("--target_runtime onnx --compute_unit cpu", "--compute_unit cpu"),
    "onnx_npu": ("--target_runtime onnx --compute_unit npu", "--compute_unit npu"),
    "onnx_npu_qnn_io": (
        "--target_runtime onnx --compute_unit npu",
        "--compute_unit npu --onnx_options qnn_offload_graph_io_quantization=0",
    ),
    "qnn_npu": ("--target_runtime qnn_dlc --compute_unit npu", "--compute_unit npu"),
}


def make_plan(bundle, root, device, backend, models=None, arms=None, chunk=256):
    if not device.strip() or backend not in BACKENDS or not 1 <= chunk <= 10000:
        raise ValueError("invalid cloud configuration")
    if any(
        min(chunk, d["count"]) * int(np.prod(bundle["shape"])) * 4 > 64 * 1024**2
        for d in bundle["data"].values()
    ):
        raise ValueError("quality upload chunk exceeds 64 MiB")
    cases = [
        c
        for c in bundle["cases"]
        if (not models or c["model_name"] in models) and (not arms or c["arm"] in arms)
    ]
    if not cases:
        raise ValueError("no cases selected")
    if models and not set(models) <= {c["model_name"] for c in cases}:
        raise ValueError("unknown model filter")
    if arms and not set(arms) <= {c["arm"] for c in cases}:
        raise ValueError("unknown arm filter")
    plan = {
        "version": 1,
        "bundle_sha256": digest(Path(root) / "manifest.json"),
        "device": device,
        "backend": backend,
        "compile_options": BACKENDS[backend][0],
        "inference_options": BACKENDS[backend][1],
        "chunk_size": chunk,
        "cases": [],
    }
    for case in cases:
        tasks = [{"key": "compile", "kind": "compile"}]
        tasks += [
            {"key": f"profile-{i}", "kind": "profile", "round": i}
            for i in range(bundle["protocol"]["rounds"])
        ]
        for split in ("validation", "test"):
            n = bundle["data"][split]["count"]
            tasks += [
                {
                    "key": f"{split}-{start}",
                    "kind": "quality",
                    "split": split,
                    "start": start,
                    "end": min(n, start + chunk),
                }
                for start in range(0, n, chunk)
            ]
        plan["cases"].append(
            {
                "id": case["id"],
                "build_status": case["status"],
                "build_error": case.get("error"),
                "tasks": tasks if case["status"] == "ready" else [],
            }
        )
    plan["maximum_jobs"] = sum(len(c["tasks"]) for c in plan["cases"])
    plan["scope"] = (
        "Same source graphs and options for all arms; vendor compilation is not a Kerneloom kernel. NPU requests may fall back; inspect raw layer placement. Profiling and labeled evaluation are separate jobs."
    )
    return plan


def rechunk_unsubmitted_quality(bundle, root, source, out, chunk):
    """Change only never-submitted quality task boundaries, retaining service job IDs."""
    from kerneloom.contracts import output_directory

    source, out = Path(source), Path(out)
    old = json.loads((source / "plan.json").read_text())
    state = json.loads((source / "state.json").read_text())
    if state["plan_sha256"] != digest(source / "plan.json"):
        raise ValueError("migration state/plan mismatch")
    cases = {c["id"]: c for c in bundle["cases"]}
    selected = [cases[c["id"]] for c in old["cases"]]
    models = sorted({c["model_name"] for c in selected})
    arms = sorted({c["arm"] for c in selected})
    expected = make_plan(
        bundle, root, old["device"], old["backend"], models, arms, old["chunk_size"]
    )
    if old != expected:
        raise ValueError("source plan does not match the unchanged bundle/recipes")
    for case in old["cases"]:
        allowed = {t["key"] for t in case["tasks"] if t["kind"] != "quality"}
        jobs = state["jobs"].get(case["id"], {})
        if set(jobs) - allowed:
            raise ValueError("cannot rechunk quality tasks already submitted or journaled")
        if any(j["status"] in ("ambiguous", "submitting") for j in jobs.values()):
            raise ValueError("resolve ambiguous submissions before migration")
    plan = make_plan(bundle, root, old["device"], old["backend"], models, arms, chunk)
    with output_directory(out) as folder:
        for item in source.iterdir():
            if item.name == ".lock":
                continue
            if item.is_symlink():
                raise ValueError("state migration does not accept symlinks")
            if item.is_dir():
                shutil.copytree(item, folder / item.name)
            else:
                shutil.copyfile(item, folder / item.name)
        write(folder / "plan.json", plan)
        state["plan_sha256"] = digest(folder / "plan.json")
        state["complete"] = False
        write(folder / "state.json", state)
        write(
            folder / "migration.json",
            {
                "source_plan_sha256": digest(source / "plan.json"),
                "source_state_sha256": digest(source / "state.json"),
                "previous_maximum_jobs": old["maximum_jobs"],
                "new_maximum_jobs": plan["maximum_jobs"],
                "retained_service_job_ids": [
                    j["job_id"]
                    for jobs in state["jobs"].values()
                    for j in jobs.values()
                    if "job_id" in j
                ],
                "scope": "Only unsubmitted quality chunk boundaries changed; all windows, graphs, batch-one input shapes, profile inputs and repetitions retained.",
            },
        )
    return plan


@contextmanager
def state_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("another cloud collector owns this state directory") from e
        yield


def collect_outputs(raw, count, classes):
    if not isinstance(raw, dict) or set(raw) != {"logits"} or not raw["logits"]:
        raise ValueError("cloud output binding mismatch")
    parts = [np.asarray(a) for a in raw["logits"]]
    if any(a.ndim != 2 or a.shape[1] != classes or a.dtype.kind != "f" for a in parts):
        raise ValueError("cloud output shape/dtype mismatch")
    array = np.concatenate(parts, axis=0)
    if array.shape != (count, classes) or not np.isfinite(array).all():
        raise ValueError("cloud output count/non-finite error")
    return array.astype("<f4")


def step(client, device, root, bundle, plan, state, out, budget):
    """One nonblocking sweep. Journal submission BEFORE a network call; never retry ambiguity."""
    used = 0
    by_id = {c["id"]: c for c in bundle["cases"]}
    cache = {}

    def persist():
        write(out / "state.json", state)

    for item in plan["cases"]:
        case = by_id[item["id"]]
        records = state["jobs"].setdefault(item["id"], {})
        for task in item["tasks"]:
            key = task["key"]
            record = records.get(key)
            if record and record["status"] in ("failed", "ambiguous", "submitting"):
                # No repeated submission after a potentially accepted network request.
                break
            if record and record["status"] == "done":
                continue
            compile_record = records.get("compile")
            if task["kind"] != "compile" and (
                not compile_record or compile_record["status"] != "done"
            ):
                break
            if record is None:
                if used >= budget:
                    break
                records[key] = record = {"status": "submitting", "submitted_at_unix": time.time()}
                persist()
                try:
                    name = f"kerneloom-{plan['bundle_sha256'][:8]}-{item['id']}-{key}"
                    if task["kind"] == "compile":
                        job = client.submit_compile_job(
                            model=str(safe_path(root, case["model"])),
                            device=device,
                            name=name,
                            input_specs={case["input"]: (tuple(case["shape"]), "float32")},
                            options=plan["compile_options"] + " --output_names logits",
                            retry=False,
                        )
                    else:
                        target = client.get_job(compile_record["job_id"]).get_target_model()
                        if target is None:
                            raise ValueError("completed compile has no target model")
                        split = task.get("split", "validation")
                        if split not in cache:
                            cache[split] = inputs(root, bundle, split)
                        start, end = (
                            (task["start"], task["end"]) if task["kind"] == "quality" else (0, 1)
                        )
                        job = client.submit_inference_job(
                            model=target,
                            device=device,
                            name=name,
                            inputs={
                                case["input"]: [
                                    np.ascontiguousarray(x) for x in cache[split][start:end]
                                ]
                            },
                            options=plan["inference_options"],
                            profile=task["kind"] == "profile",
                            retry=False,
                        )
                    record.update(status="pending", job_id=job.job_id)
                except Exception as error:  # noqa: BLE001 - retain per-candidate/network failures
                    record.update(
                        status="ambiguous",
                        error_type=type(error).__name__,
                        action="Inspect service jobs before repairing journal; automatic resubmission disabled.",
                    )
                used += 1
                persist()
                break  # At most one new job per case in a sweep; interleave arms.
            try:
                job = client.get_job(record["job_id"])
                status = job.get_status()
                if not status.finished:
                    break
                if not status.success:
                    record.update(status="failed", error=str(status))
                    persist()
                    break
                folder = out / item["id"]
                folder.mkdir(exist_ok=True)
                if task["kind"] == "compile":
                    target = job.get_target_model()
                    if target is None:
                        raise ValueError("compile returned no model")
                    record["target_model_id"] = target.model_id
                    suffix = ".dlc" if plan["backend"] == "qnn_npu" else ".onnx"
                    downloaded = job.download_target_model(str(folder / ("compiled" + suffix)))
                    if not downloaded:
                        raise ValueError("compiled artifact unavailable")
                    artifact = Path(downloaded).resolve()
                    if not artifact.is_relative_to(folder.resolve()) or not artifact.exists():
                        raise ValueError("compiled artifact escaped result directory")
                    files = (
                        [artifact]
                        if artifact.is_file()
                        else sorted(p for p in artifact.rglob("*") if p.is_file())
                    )
                    if not files:
                        raise ValueError("empty compiled artifact")
                    record["compiled_files"] = {
                        str(p.relative_to(out.resolve())): digest(p) for p in files
                    }
                    record["compiled_bytes"] = sum(p.stat().st_size for p in files)
                elif task["kind"] == "profile":
                    profile = job.download_profile()
                    if not profile:
                        raise ValueError("successful profiling job has no profile")
                    file = folder / f"{key}.json"
                    write(file, profile)
                    record["file"] = str(file.relative_to(out))
                    record["sha256"] = digest(file)
                else:
                    array = collect_outputs(
                        job.download_output_data(), task["end"] - task["start"], case["classes"]
                    )
                    file = folder / f"{key}.f32"
                    array.tofile(file)
                    record["file"] = str(file.relative_to(out))
                    record["sha256"] = digest(file)
                record.update(status="done", collected_at_unix=time.time())
                persist()
            except Exception as error:  # noqa: BLE001 - retain per-candidate/network failures
                # Download/network errors can be retried without submitting another job.
                record["collection_error_type"] = type(error).__name__
                persist()
                break
    state["complete"] = all(
        all(
            state["jobs"].get(c["id"], {}).get(t["key"], {}).get("status") == "done"
            for t in c["tasks"]
        )
        for c in plan["cases"]
    )
    state["pending_jobs"] = sum(
        r["status"] == "pending" for jobs in state["jobs"].values() for r in jobs.values()
    )
    state["terminal_failures"] = sum(
        r["status"] in ("failed", "ambiguous", "submitting")
        for jobs in state["jobs"].values()
        for r in jobs.values()
    )
    persist()
    return used


def client_from_environment():
    import qai_hub as hub

    token = os.environ.get("QAI_HUB_API_TOKEN")
    if token:
        return hub.Client(config=hub.ClientConfig(api_token=token))
    # SDK may read a user-created config; never print token/config contents.
    return hub.Client()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["plan", "run", "devices", "rechunk"])
    p.add_argument("--bundle", type=Path)
    p.add_argument("--from-state", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device")
    p.add_argument("--backend", choices=BACKENDS, default="onnx_cpu")
    p.add_argument("--models", nargs="+")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--max-new-jobs", type=int, default=12)
    p.add_argument("--watch-seconds", type=int, default=0)
    a = p.parse_args()
    if a.command == "devices":
        client = client_from_environment()
        for device in client.get_devices(name=a.device or ""):
            print(str(device))
        return
    if a.command == "rechunk":
        if a.bundle is None or a.out is None or a.from_state is None:
            p.error("rechunk requires --bundle, --out, --from-state")
        result = rechunk_unsubmitted_quality(
            load_bundle(a.bundle), a.bundle, a.from_state, a.out, a.chunk_size
        )
        print(json.dumps({"maximum_jobs": result["maximum_jobs"], "submitted": 0}))
        return
    if a.bundle is None or a.out is None or not a.device:
        p.error("--bundle, --out and --device are required")
    if not 0 <= a.max_new_jobs <= 2000 or not 0 <= a.watch_seconds <= 14400:
        p.error("job budget must be 0..2000; watch duration 0..14400")
    bundle = load_bundle(a.bundle)
    plan = make_plan(bundle, a.bundle, a.device, a.backend, a.models, a.arms, a.chunk_size)
    with state_lock(a.out):
        path = a.out / "plan.json"
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("immutable plan changed; use a new output directory")
        write(path, plan)
        if a.command == "plan":
            print(
                json.dumps(
                    {"plan": str(path), "maximum_jobs": plan["maximum_jobs"], "submitted": 0}
                )
            )
            return
        import qai_hub as hub

        if str(hub.__version__) != "0.59.0":
            raise ValueError("use the pinned qai-hub==0.59.0 experiment SDK")
        client = client_from_environment()
        matches = [d for d in client.get_devices(name=a.device) if d.name == a.device]
        if len(matches) != 1:
            raise ValueError("device must exactly match one available catalog entry; run devices")
        device = matches[0]
        state_path = a.out / "state.json"
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {
                "version": 1,
                "plan_sha256": digest(path),
                "sdk_version": str(hub.__version__),
                "device_snapshot": str(device),
                "jobs": {},
                "complete": False,
            }
        )
        if state["plan_sha256"] != digest(path):
            raise ValueError("state/plan hash mismatch")
        deadline, budget = time.monotonic() + a.watch_seconds, a.max_new_jobs
        while True:
            budget -= step(client, device, a.bundle, bundle, plan, state, a.out, budget)
            print(
                json.dumps(
                    {
                        "complete": state["complete"],
                        "remaining_submission_budget": budget,
                        "terminal_failures": state["terminal_failures"],
                    }
                ),
                flush=True,
            )
            if (
                state["complete"]
                or time.monotonic() >= deadline
                or (budget == 0 and state["pending_jobs"] == 0)
            ):
                break
            time.sleep(min(15, max(0, deadline - time.monotonic())))
        if not state["complete"]:
            raise SystemExit(2)  # Pending/failed is not a successful hardware benchmark.


if __name__ == "__main__":
    main()
