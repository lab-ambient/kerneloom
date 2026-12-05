"""Device evidence must fail closed on incomplete data, changed plans, and ambiguous submits."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

MOBILE = Path(__file__).resolve().parents[1] / "experiments/mobile"
sys.path.insert(0, str(MOBILE))
from cloud import collect_outputs, make_plan, state_lock, step
from common import digest, load_bundle, metrics, quality, safe_path, write
from report import summarize


def fixture_bundle(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    x = np.arange(8, dtype="<f4").reshape(4, 1, 2)
    cases = []
    for arm in ("fp32", "direct_dynamic_int8", "weighted_fp32"):
        model = root / f"{arm}.onnx"
        model.write_bytes(b"test-graph-" + arm.encode())
        expected = root / f"{arm}.f32"
        np.zeros((4, 2), dtype="<f4").tofile(expected)
        cases.append(
            {
                "id": "model--" + arm,
                "model_name": "model",
                "arm": arm,
                "status": "ready",
                "model": model.name,
                "shape": [1, 2],
                "classes": 2,
                "input": "signal",
                "validation_expected": expected.name,
                "test_expected": expected.name,
                "size_bytes": 200 if arm == "weighted_fp32" else 400,
            }
        )
    x.tofile(root / "data.f32")
    protocol = json.loads((MOBILE / "protocol.json").read_text())
    bundle = {
        "version": 1,
        "shape": [1, 2],
        "protocol": protocol,
        "smoke_only": False,
        "cases": cases,
        "data": {
            s: {"file": "data.f32", "count": 4, "labels": [0, 0, 1, 1]}
            for s in ("validation", "test")
        },
        "files": {p.name: digest(p) for p in root.iterdir()},
    }
    write(root / "manifest.json", bundle)
    return root, bundle


def test_bundle_detects_tampering_and_path_escape(tmp_path):
    root, _ = fixture_bundle(tmp_path)
    assert len(load_bundle(root)["cases"]) == 3
    (root / "data.f32").write_bytes(b"bad")
    with pytest.raises(ValueError, match="hash"):
        load_bundle(root)
    for path in ("../secret", "/tmp/secret", "a//b", "a\\b"):
        with pytest.raises(ValueError):
            safe_path(root, path)
    (root / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        safe_path(root, "escape/other")


def test_confusion_metrics_and_invalid_predictions():
    value = metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert value["confusion"] == [[1, 1], [0, 2]]
    assert value["accuracy"] == 0.75
    assert value["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    for bad in ([0], [0, 0, -1, 1], [0.0, 0.0, 1.0, 1.0]):
        with pytest.raises(ValueError):
            metrics([0, 0, 1, 1], bad, 2)
    assert isinstance(
        quality(
            value,
            value,
            {
                "min_accuracy": 0.7,
                "max_accuracy_drop": 0,
                "max_macro_f1_drop": 0,
                "max_class_recall_drop": 0,
            },
        ),
        bool,
    )


def record_for(root, bundle):
    return {
        "version": 1,
        "kind": "android_cpu",
        "bundle_sha256": digest(root / "manifest.json"),
        "smoke_only": False,
        "complete": True,
        "cases": [
            {
                "id": c["id"],
                "status": "ok",
                "validation": {"predictions": [0, 0, 1, 1]},
                "test": {"predictions": [0, 0, 1, 1]},
                "rounds": [
                    {"index": i, "samples_ms": [1.0 if c["arm"] == "weighted_fp32" else 2.0] * 1000}
                    for i in range(5)
                ],
            }
            for c in bundle["cases"]
        ],
    }


def test_selection_never_reselects_after_test_failure(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    record = record_for(root, bundle)
    result = summarize(bundle, record, digest(root / "manifest.json"))
    assert result["comparisons"][0]["strict_exploratory_win"]
    record["cases"][2]["test"]["predictions"] = [1, 1, 0, 0]
    result = summarize(bundle, record, digest(root / "manifest.json"))
    assert result["comparisons"][0]["kerneloom"].endswith("weighted_fp32")
    assert not result["comparisons"][0]["kerneloom_test_pass"]
    assert not result["comparisons"][0]["strict_exploratory_win"]
    json.dumps(result, allow_nan=False)


def test_missing_rows_smoke_and_emulator_cannot_be_hardware_wins(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    r = record_for(root, bundle)
    r["emulator"] = True
    assert not summarize(bundle, r, r["bundle_sha256"])["comparisons"][0]["strict_exploratory_win"]
    r["emulator"] = False
    r["smoke_only"] = True
    assert not summarize(bundle, r, r["bundle_sha256"])["comparisons"][0]["strict_exploratory_win"]
    r["cases"].pop()
    with pytest.raises(ValueError, match="missing"):
        summarize(bundle, r, r["bundle_sha256"])


def test_incomplete_quality_and_nonfinite_timing(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    r = record_for(root, bundle)
    r["cases"][2]["test"]["predictions"] = [1]
    s = summarize(bundle, r, r["bundle_sha256"])
    assert s["rows"][2]["status"] == "incomplete"
    r["cases"][0]["rounds"][0]["samples_ms"] = [float("nan")]
    with pytest.raises(ValueError, match="invalid latency"):
        summarize(bundle, r, r["bundle_sha256"])


class FakeJob:
    def __init__(self, job_id, finished=False, success=True):
        self.job_id = job_id
        self.status = SimpleNamespace(finished=finished, success=success)

    def get_status(self):
        return self.status

    def get_target_model(self):
        return SimpleNamespace(model_id="target-" + self.job_id)

    def download_target_model(self, filename):
        Path(filename).write_bytes(b"compiled model")
        return filename

    def download_profile(self):
        return {"execution_summary": {"estimated_inference_time": 123}, "execution_detail": []}

    def download_output_data(self):
        return {"logits": [np.ones((2, 2), dtype="f4")]}


class FakeClient:
    def __init__(self):
        self.jobs = {}
        self.submissions = []
        self.raise_after_submit = False

    def submit_compile_job(self, **kw):
        self.submissions.append(kw)
        job = FakeJob(str(len(self.submissions)))
        self.jobs[job.job_id] = job
        if self.raise_after_submit:
            raise TimeoutError("Request may have been accepted")
        return job

    submit_inference_job = submit_compile_job

    def get_job(self, job_id):
        return self.jobs[job_id]


def setup_cloud(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    plan = make_plan(bundle, root, "real catalog name", "onnx_cpu", chunk=2)
    out = tmp_path / "cloud"
    out.mkdir()
    return root, bundle, plan, out, {"jobs": {}}, FakeClient()


def test_cloud_budget_pending_and_resume_do_not_duplicate(tmp_path):
    root, b, plan, out, state, client = setup_cloud(tmp_path)
    assert plan["maximum_jobs"] == 30
    assert step(client, "device", root, b, plan, state, out, 1) == 1
    assert len(client.submissions) == 1
    assert step(client, "device", root, b, plan, state, out, 0) == 0
    assert len(client.submissions) == 1
    client.jobs["1"].status.finished = True
    assert step(client, "device", root, b, plan, state, out, 1) == 1
    assert client.submissions[-1]["profile"] is True
    assert client.submissions[-1]["options"] == "--compute_unit cpu"
    assert client.submissions[-1]["inputs"]["signal"][0].shape == (1, 2)
    assert state["jobs"]["model--fp32"]["compile"]["status"] == "done"


def test_cloud_ambiguous_acceptance_is_not_automatically_retried(tmp_path):
    root, b, plan, out, state, client = setup_cloud(tmp_path)
    plan["cases"] = plan["cases"][:1]
    client.raise_after_submit = True
    step(client, "device", root, b, plan, state, out, 10)
    step(client, "device", root, b, plan, state, out, 10)
    assert len(client.submissions) == 1
    assert state["terminal_failures"] == 1
    assert not state["complete"]


def test_cloud_failed_job_retained_and_lock_exclusive(tmp_path):
    root, b, plan, out, state, client = setup_cloud(tmp_path)
    plan["cases"] = plan["cases"][:1]
    step(client, "device", root, b, plan, state, out, 1)
    client.jobs["1"].status = SimpleNamespace(finished=True, success=False)
    step(client, "device", root, b, plan, state, out, 10)
    assert state["jobs"]["model--fp32"]["compile"]["status"] == "failed"
    assert len(client.submissions) == 1
    with state_lock(out), pytest.raises(RuntimeError), state_lock(out):
        pass


def test_cloud_output_shapes_and_plan_filters(tmp_path):
    a = collect_outputs({"logits": [np.ones((1, 2)), np.ones((1, 2))]}, 2, 2)
    assert a.shape == (2, 2)
    for raw in ({"wrong": [a]}, {"logits": [np.ones((1, 3))]}, {"logits": [a * float("nan")]}):
        with pytest.raises(ValueError):
            collect_outputs(raw, 2, 2)
    root, bundle = fixture_bundle(tmp_path)
    with pytest.raises(ValueError):
        make_plan(bundle, root, "device", "onnx_cpu", arms=["invented"])


def test_pinned_sdk_signatures_when_installed():
    hub = pytest.importorskip("qai_hub")
    import inspect

    assert str(hub.__version__) == "0.59.0"
    assert "profile" in inspect.signature(hub.Client.submit_inference_job).parameters
    assert "retry" in inspect.signature(hub.Client.submit_compile_job).parameters
    assert hasattr(hub.InferenceJob, "download_profile")
    assert hasattr(hub.ClientConfig(api_token="test-not-a-real-key"), "api_token")


def test_complete_cloud_collection_and_raw_hashes(tmp_path):
    from report import cloud_record

    root, bundle, plan, out, state, client = setup_cloud(tmp_path)
    write(out / "plan.json", plan)
    state.update(
        plan_sha256=digest(out / "plan.json"),
        sdk_version="0.59.0",
        device_snapshot="fake test device",
    )
    for _ in range(35):
        for job in client.jobs.values():
            job.status.finished = True
        step(client, "device", root, bundle, plan, state, out, 30)
        if state["complete"]:
            break
    assert state["complete"]
    assert len(client.submissions) == plan["maximum_jobs"]
    record = cloud_record(root, bundle, out)
    assert all(c["status"] == "ok" for c in record["cases"])
    assert all(len(c["test"]["predictions"]) == 4 for c in record["cases"])
    summary = summarize(bundle, record, digest(root / "manifest.json"))
    assert all("p50_ms" not in r for r in summary["rows"])
    assert summary["rows"][0]["vendor_median_estimate_ms"] == 0.123
    (out / "model--fp32" / "test-0.f32").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        cloud_record(root, bundle, out)


def test_no_strict_win_for_truncated_timing(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    record = record_for(root, bundle)
    for row in record["cases"]:
        row["rounds"][0]["samples_ms"] = [1.0]
    summary = summarize(bundle, record, record["bundle_sha256"])
    assert not summary["comparisons"][0]["strict_exploratory_win"]


def test_published_mobile_host_evidence_is_recomputable():
    import gzip

    results = MOBILE / "results"
    if not results.exists():
        pytest.skip("host publication not present in this checkout")
    for summary_path in results.rglob("host-*.json"):
        saved = json.loads(summary_path.read_text())
        raw = summary_path.parent / saved["evidence"]["raw"]
        assert digest(raw) == saved["evidence"]["raw_gzip_sha256"]
        record = json.loads(gzip.decompress(raw.read_bytes()))
        regenerated = summarize(record["manifest"], record["result"], saved["bundle_sha256"])
        assert regenerated == {k: v for k, v in saved.items() if k != "evidence"}
        assert regenerated["kind"] == "host_cpu"
        assert len(regenerated["rows"]) == 42
        assert len(regenerated["comparisons"]) == 6
        assert not regenerated["smoke_only"]


def test_preparation_uses_matched_reduced_range_graphs(tmp_path):
    """Exercise the actual bundle builder, including both factorized quantization arms."""
    import importlib.util

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    spec = importlib.util.spec_from_file_location("mobile_prepare", MOBILE / "prepare.py")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    source = tmp_path / "source"
    model_dir = source / "cnn-seed-7"
    model_dir.mkdir(parents=True)
    rng = np.random.default_rng(31)
    weight = (rng.normal(size=(32, 2)) @ rng.normal(size=(2, 12))).astype("f4")
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["signal", "weight"], ["logits"], name="projection")],
            "rank-two-classifier",
            [helper.make_tensor_value_info("signal", TensorProto.FLOAT, [1, 32])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 12])],
            [numpy_helper.from_array(weight, "weight")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(model, model_dir / "reference.onnx")
    write(
        source / "training-summary.json",
        {
            "dataset": "synthetic",
            "models": [{"name": "cnn-seed-7", "sha256": digest(model_dir / "reference.onnx")}],
        },
    )
    for split in ("calibration", "validation", "test"):
        np.savez(source / f"{split}.npz", signal=rng.normal(size=(64, 1, 32)).astype("f4"))
        samples = [{"id": f"{split}-{i}", "group": split, "condition": "normal"} for i in range(64)]
        write(
            source / f"{split}.json", {"version": 1, "arrays": f"{split}.npz", "samples": samples}
        )
        write(
            source / f"{split}-labels.json",
            {"labels": {s["id"]: [i % 12] for i, s in enumerate(samples)}},
        )
    out = tmp_path / "bundle"
    prepare.build(source, out, ["cnn-seed-7"], limit=8)
    bundle = load_bundle(out)
    assert all(c["status"] == "ready" for c in bundle["cases"]), bundle["cases"]
    quantized = [c for c in bundle["cases"] if "int8" in c["arm"] or "qdq" in c["arm"]]
    assert len(quantized) == 4
    for case in quantized:
        graph = onnx.load(out / case["model"])
        weights = [
            numpy_helper.to_array(t)
            for t in graph.graph.initializer
            if t.data_type == TensorProto.INT8 and len(t.dims) >= 2
        ]
        assert weights, case["id"]
        assert all(w.min() >= -64 and w.max() <= 64 for w in weights), case["id"]
        for split in ("validation", "test"):
            values = np.fromfile(out / case[f"{split}_expected"], dtype="<f4")
            assert values.size == 8 * 12 and np.isfinite(values).all()


def test_numerically_incompatible_candidate_is_excluded_even_with_correct_predictions(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    record = record_for(root, bundle)
    record["cases"][2]["test"]["host_tolerance_mismatches"] = 1
    summary = summarize(bundle, record, record["bundle_sha256"])
    rejected = summary["rows"][2]
    assert rejected["status"] == "incompatible"
    assert rejected["test"]["accuracy"] == 1.0
    assert summary["comparisons"][0]["kerneloom"] != "model--weighted_fp32"
    assert not summary["comparisons"][0]["strict_exploratory_win"]


def test_rechunk_preserves_pending_jobs_and_complete_window_coverage(tmp_path):
    from cloud import rechunk_unsubmitted_quality

    root, bundle = fixture_bundle(tmp_path)
    plan = make_plan(bundle, root, "device", "onnx_cpu", chunk=1)
    source = tmp_path / "old-state"
    write(source / "plan.json", plan)
    state = {
        "plan_sha256": digest(source / "plan.json"),
        "jobs": {plan["cases"][0]["id"]: {"compile": {"status": "pending", "job_id": "keep-job"}}},
        "complete": False,
    }
    write(source / "state.json", state)
    dest = tmp_path / "new-state"
    changed = rechunk_unsubmitted_quality(bundle, root, source, dest, 10000)
    assert changed["maximum_jobs"] < plan["maximum_jobs"]
    new_state = json.loads((dest / "state.json").read_text())
    assert new_state["jobs"] == state["jobs"]
    assert new_state["plan_sha256"] == digest(dest / "plan.json")
    for case in changed["cases"]:
        quality = [t for t in case["tasks"] if t["kind"] == "quality"]
        assert len(quality) == 2
        assert all(t["start"] == 0 and t["end"] == 4 for t in quality)
    state["jobs"][plan["cases"][0]["id"]]["validation-0"] = {
        "status": "pending",
        "job_id": "must-not-repeat",
    }
    write(source / "state.json", state)
    with pytest.raises(ValueError, match="already submitted"):
        rechunk_unsubmitted_quality(bundle, root, source, tmp_path / "rejected", 10000)


def test_tuned_control_remains_in_direct_pool(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    bundle["cases"][1]["arm"] = "direct_tuned"
    bundle["cases"][1]["family"] = "direct"
    record = record_for(root, bundle)
    result = summarize(bundle, record, record["bundle_sha256"])
    assert result["comparisons"][0]["direct"] == "model--direct_dynamic_int8"


def test_cloud_trace_statistics_do_not_replace_vendor_estimate(tmp_path):
    root, bundle = fixture_bundle(tmp_path)
    record = record_for(root, bundle)
    record["kind"] = "qualcomm_cloud"
    for row in record["cases"]:
        row["raw_profiles"] = [{"execution_summary": {"all_inference_times": [1000, 2000, 3000]}}]
    summary = summarize(bundle, record, record["bundle_sha256"])
    row = summary["rows"][0]
    assert row["vendor_median_estimate_ms"] == 2.0
    assert row["vendor_trace_median_ms"] == 2.0
    assert row["vendor_trace_p95_ms"] == pytest.approx(2.9)
    assert row["vendor_trace_samples"] == 3
    assert "p50_ms" not in row
    record["cases"][0]["raw_profiles"][0]["execution_summary"]["all_inference_times"] = [
        float("nan")
    ]
    with pytest.raises(ValueError, match="invalid vendor inference trace"):
        summarize(bundle, record, record["bundle_sha256"])


@pytest.mark.parametrize("candidate_family", ["temporal", "rewrite"])
def test_temporal_audit_requires_quality_and_speed_against_each_control(candidate_family):
    from copy import deepcopy

    from audit_temporal import audit

    score = {"accuracy": 0.9, "macro_f1": 0.9, "recall": [0.9, 0.9]}

    def row(ident, family, latency):
        return {
            "id": ident,
            "arm": ident,
            "model": "cnn",
            "family": family,
            "status": "ok",
            "validation": deepcopy(score),
            "test": deepcopy(score),
            "vendor_trace_round_median_ms": [latency] * 5,
        }

    s = {
        "kind": "qualcomm_cloud",
        "complete": True,
        "smoke_only": False,
        "rows": [
            row("fp32", "direct", 2),
            row("qdq", "direct", 0.9),
            row("thin", candidate_family, 1),
        ],
    }
    policy = {
        "min_accuracy": 0.75,
        "max_accuracy_drop": 0,
        "max_macro_f1_drop": 0,
        "max_class_recall_drop": 0.05,
    }
    a = audit(s, policy)["comparisons"]
    assert a[0]["observed_accuracy_preserving_speedup"]
    assert not a[1]["observed_accuracy_preserving_speedup"]  # faster ORT recipe still visible
    s["rows"][2]["test"]["accuracy"] = 0.899
    assert not audit(s, policy)["comparisons"][0]["observed_accuracy_preserving_speedup"]
    s["rows"][2]["test"]["accuracy"] = 0.9
    s["rows"][2]["vendor_trace_round_median_ms"][-1] = 2.1
    assert not audit(s, policy)["comparisons"][0]["observed_accuracy_preserving_speedup"]
    s["complete"] = False
    assert all(r["status"] == "incomplete" for r in audit(s, policy)["comparisons"])


def test_published_evidence_recomputes_and_detects_tampering(tmp_path):
    import gzip

    from recompute import verify

    root, bundle = fixture_bundle(tmp_path)
    record = record_for(root, bundle)
    record["kind"] = "qualcomm_cloud"
    (root / "manifest.json.gz").write_bytes(gzip.compress((root / "manifest.json").read_bytes()))
    (root / "collected.json.gz").write_bytes(gzip.compress(json.dumps(record).encode()))
    write(root / "summary.json", summarize(bundle, record, record["bundle_sha256"]))
    write(
        root / "index.json",
        {
            "bundle_sha256": record["bundle_sha256"],
            "files": {
                n: {"bytes": (root / n).stat().st_size, "sha256": digest(root / n)}
                for n in ("manifest.json.gz", "collected.json.gz", "summary.json")
            },
        },
    )
    assert verify(root) == {"verified": True, "complete": True, "cases": 3}
    import hashlib

    profile = {
        "execution_summary": {"all_inference_times": [100, 200], "estimated_inference_time": 100}
    }
    extra = {
        "index": {
            "bundle_sha256": record["bundle_sha256"],
            "records": [
                {
                    "file": "profile.json",
                    "status": "ok",
                    "trace_samples": 2,
                    "trace_median_ms": 0.15,
                    "trace_p95_ms": 0.195,
                    "trace_min_ms": 0.1,
                    "vendor_estimate_ms": 0.1,
                    "sha256": hashlib.sha256(
                        (json.dumps(profile, indent=2) + "\n").encode()
                    ).hexdigest(),
                }
            ],
        },
        "profiles": {"profile.json": profile},
    }

    def store_extra():
        file = root / "quality-profiles.json.gz"
        file.write_bytes(gzip.compress(json.dumps(extra).encode()))
        index = json.loads((root / "index.json").read_text())
        index["files"][file.name] = {"bytes": file.stat().st_size, "sha256": digest(file)}
        write(root / "index.json", index)

    store_extra()
    assert verify(root)["verified"]
    extra["index"]["records"][0]["trace_median_ms"] = 0.4
    store_extra()
    with pytest.raises(ValueError, match="supplementary statistics"):
        verify(root)
    with (root / "collected.json.gz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify(root)


def test_supplementary_profile_collector_only_reads_existing_quality_jobs(tmp_path):
    from quality_profiles import collect

    root, bundle = fixture_bundle(tmp_path)
    plan = make_plan(bundle, root, "device", "onnx_cpu")
    source = tmp_path / "state"
    write(source / "plan.json", plan)
    state = {
        "complete": True,
        "plan_sha256": digest(source / "plan.json"),
        "jobs": {
            c["id"]: {
                t["key"]: {"status": "done", "job_id": c["id"] + "-" + t["key"]} for t in c["tasks"]
            }
            for c in plan["cases"]
        },
    }
    write(source / "state.json", state)
    called = []

    class ReadOnlyClient:
        def get_job(self, ident):
            called.append(ident)
            return SimpleNamespace(
                get_status=lambda: SimpleNamespace(success=True),
                download_profile=lambda: {
                    "execution_summary": {
                        "all_inference_times": [100, 200],
                        "estimated_inference_time": 100,
                    }
                },
            )

    result = collect(ReadOnlyClient(), source, tmp_path / "profiles")
    assert result["hardware_jobs_submitted"] == 0
    assert len(called) == 6
    assert all("validation-" in j or "test-" in j for j in called)
    assert all(
        r["trace_median_ms"] == 0.15 and r["trace_samples"] == 2 and r["requested_input_count"] == 4
        for r in result["records"]
    )
    (source / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="hash-matched"):
        collect(ReadOnlyClient(), source, tmp_path / "bad")
    assert len(called) == 6


def test_native_rewrite_audit_cannot_hide_quality_loss_to_fp32():
    from audit_temporal import audit

    def row(name, family, accuracy, latency):
        score = {"accuracy": accuracy, "macro_f1": accuracy, "recall": [accuracy]}
        return {
            "id": name,
            "arm": name,
            "model": "test",
            "family": family,
            "status": "ok",
            "validation": score,
            "test": score,
            "round_p50_ms": [latency] * 5,
        }

    summary = {
        "kind": "host_cpu",
        "complete": True,
        "smoke_only": False,
        "rows": [
            row("fp32", "direct", 0.9, 4),
            row("qdq", "direct", 0.88, 2),
            row("proposal", "rewrite", 0.89, 1),
        ],
    }
    policy = {
        "min_accuracy": 0.75,
        "max_accuracy_drop": 0,
        "max_macro_f1_drop": 0,
        "max_class_recall_drop": 0.05,
    }
    result = audit(summary, policy)
    comparison = next(r for r in result["comparisons"] if r["direct"] == "qdq")
    assert comparison["test_quality_pass"]
    assert comparison["all_round_ranges_separated_by_5_percent"]
    assert not comparison["fp32_test_quality_pass"]
    assert not comparison["observed_accuracy_preserving_speedup"]
    assert result["scope"].startswith("Host CPU confirmation")


def test_lowlevel_evidence_rejects_invented_metrics_and_timing():
    from verify_lowlevel import verify_scores, verify_timing

    score = metrics([0, 0, 1, 1], [0, 1, 1, 1], 2)
    verify_scores(score)
    with pytest.raises(ValueError, match="metrics differ"):
        verify_scores({**score, "accuracy": 1.0})
    with pytest.raises(ValueError, match="confusion"):
        verify_scores({**score, "confusion": [[2, -1], [0, 3]]})
    values = [0.1, 0.12, 0.11, 0.2]
    row = {
        "raw_ms": values,
        "p50_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }
    assert verify_timing([row], 4) == [row["p50_ms"]]
    with pytest.raises(ValueError, match="summary differs"):
        verify_timing([{**row, "p50_ms": 0.01}], 4)
    with pytest.raises(ValueError, match="invalid raw"):
        verify_timing([{**row, "raw_ms": [0.1, float("nan"), 0.11, 0.2]}], 4)
    with pytest.raises(ValueError, match="invalid raw"):
        verify_timing([row], 5)


def test_published_lowlevel_screening_is_recomputable():
    from verify_lowlevel import verify

    assert verify(MOBILE / "results/lowlevel-validation") == {
        "verified": True,
        "models": 12,
        "attempts": 348,
        "executed": 264,
        "failed": 84,
        "selected": 9,
        "runtime_configurations": 324,
    }


def test_qnn_io_followup_changes_only_explicit_inference_option(tmp_path):
    from cloud import BACKENDS

    root, _ = fixture_bundle(tmp_path)
    bundle = load_bundle(root)
    usual = make_plan(bundle, root, "device", "onnx_npu", arms=["fp32"], chunk=4)
    tuned = make_plan(bundle, root, "device", "onnx_npu_qnn_io", arms=["fp32"], chunk=4)
    assert usual["compile_options"] == tuned["compile_options"]
    assert usual["cases"] == tuned["cases"]
    assert usual["bundle_sha256"] == tuned["bundle_sha256"]
    assert tuned["inference_options"] == BACKENDS["onnx_npu_qnn_io"][1]
    assert "qnn_offload_graph_io_quantization=0" in tuned["inference_options"]
    assert usual["inference_options"] != tuned["inference_options"]
