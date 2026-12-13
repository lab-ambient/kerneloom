"""Bounded ONNX PTQ experiments; failed candidates remain visible."""

import html
import math
import platform
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from . import __version__
from .calibration import Reader, select
from .contracts import (
    ContractError,
    Dataset,
    disjoint,
    inspect_model,
    output_directory,
    session,
    sha256,
    write_json,
)
from .factorization import FactorizationProfile
from .factorization import targets as factorization_targets
from .metrics import benchmark, fidelity, outputs
from .policy import quality_pass, resource_pass, worst_round_ratio
from .recipes import options_for
from .rewrites import rewrite
from .robustness import StressEvaluator, load_suite
from .search import rank, recipes
from .storage import fp16_weight_storage
from .tasks import classification


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class Settings:
    calibration_count: int = 32
    seed: int = 0
    repeats: int = 100
    warmup: int = 10
    threads: int = 1
    max_candidates: int = 6
    max_relative_l2: float = 0.1
    min_cosine: float = 0.99
    objective: str = "size"
    quality_policy: str = "fidelity"
    max_accuracy_drop: float = 0.01
    max_macro_f1_drop: float = 0.01
    max_class_recall_drop: float = 0.05
    max_latency_ratio: float | None = None
    min_size_reduction: float = 0.0
    timing_rounds: int = 1
    include_fp16_storage: bool = False
    search_strategy: str = "recipes"
    beam_width: int = 3
    min_accuracy: float | None = None
    factorization_method: str = "weighted"
    factorization_energies: tuple[float, ...] = (0.99, 0.999, 0.9999)
    factorization_tokens: int = 64
    layerwise_int8: bool = False
    max_round_latency_ratio: float | None = None

    def validate(self):
        if self.search_strategy not in (
            "recipes",
            "greedy",
            "beam",
            "random",
            "structural",
            "layerwise",
            "layerwise_random",
            "ort_tuned",
            "algebraic",
        ):
            raise ContractError("unknown search_strategy")
        if self.factorization_method not in ("weighted", "svd"):
            raise ContractError("factorization_method must be weighted or svd")
        if (
            not isinstance(self.factorization_energies, (list, tuple))
            or not 1 <= len(self.factorization_energies) <= 3
            or any(not _finite_number(v) or not 0 < v <= 1 for v in self.factorization_energies)
            or len(set(self.factorization_energies)) != len(self.factorization_energies)
        ):
            raise ContractError("factorization_energies needs 1..3 unique values in (0, 1]")
        if type(self.factorization_tokens) is not int or not 1 <= self.factorization_tokens <= 1024:
            raise ContractError("factorization_tokens must be an integer in [1, 1024]")
        if type(self.beam_width) is not int or not 1 <= self.beam_width <= 8:
            raise ContractError("beam_width must be an integer in [1, 8]")
        if self.min_accuracy is not None and (
            not _finite_number(self.min_accuracy)
            or not 0 <= self.min_accuracy <= 1
            or self.quality_policy != "classification"
        ):
            raise ContractError("min_accuracy requires classification and a value in [0, 1]")
        if type(self.layerwise_int8) is not bool:
            raise ContractError("layerwise_int8 must be boolean")
        if type(self.include_fp16_storage) is not bool:
            raise ContractError("include_fp16_storage must be boolean")
        for name, lo, hi in [
            ("calibration_count", 1, 10000),
            ("seed", 0, 2**32 - 1),
            ("repeats", 1, 100000),
            ("warmup", 0, 10000),
            ("threads", 1, 64),
            ("max_candidates", 1, 32),
            ("timing_rounds", 1, 20),
        ]:
            v = getattr(self, name)
            if type(v) is not int or not lo <= v <= hi:
                raise ContractError(f"{name} must be an integer in [{lo}, {hi}]")
        for name in ("max_relative_l2", "min_cosine"):
            v = getattr(self, name)
            if not _finite_number(v):
                raise ContractError(f"{name} must be finite")
        if not 0 <= self.max_relative_l2 <= 10 or not -1 <= self.min_cosine <= 1:
            raise ContractError("quality thresholds out of range")
        if self.quality_policy not in ("fidelity", "classification"):
            raise ContractError("quality_policy must be fidelity or classification")
        for name in (
            "max_accuracy_drop",
            "max_macro_f1_drop",
            "max_class_recall_drop",
            "min_size_reduction",
        ):
            value = getattr(self, name)
            if not _finite_number(value) or not 0 <= value < 1:
                raise ContractError(f"{name} must be finite in [0, 1)")
        if self.max_round_latency_ratio is not None:
            value = self.max_round_latency_ratio
            if not _finite_number(value) or value <= 0:
                raise ContractError("max_round_latency_ratio must be finite and positive")
            if self.timing_rounds < 2:
                raise ContractError("max_round_latency_ratio requires at least two timing rounds")
        if self.max_latency_ratio is not None:
            value = self.max_latency_ratio
            if not _finite_number(value) or value <= 0:
                raise ContractError("max_latency_ratio must be finite and positive")
        if self.objective not in ("size", "latency"):
            raise ContractError("objective must be size or latency")


def feasible(metrics, settings):
    return (
        metrics["exact_outputs_match"]
        and metrics["max_relative_l2"] <= settings.max_relative_l2
        and metrics["min_cosine"] >= settings.min_cosine
    )


def choose(candidates, baseline, settings):
    key = (
        (lambda c: c["size_bytes"])
        if settings.objective == "size"
        else (lambda c: c["timing"]["p50_ms"])
    )
    eligible = [
        c
        for c in candidates
        if c["status"] == "ok"
        and quality_pass(c, settings)
        and resource_pass(c, baseline, settings)
        and key(c) < key(baseline)
    ]
    return min(eligible, key=key)["name"] if eligible else None


def report_html(report):
    rows = []
    stress_rows = []
    budget = report.get("settings", {}).get("max_round_latency_ratio")
    settings = Settings(**report["settings"]) if budget is not None else None
    for c in [report["baseline"], *report["candidates"]]:
        values = [
            c["name"],
            c["status"],
            c.get("size_bytes", "—"),
            c.get("timing", {}).get("p50_ms", "—"),
            f"{worst_round_ratio(c, report['baseline'], settings):.5f} / {budget}"
            if settings is not None and c.get("status") == "ok"
            else "—",
            c.get("fidelity", {}).get("max_relative_l2", "—"),
            c.get("quality_pass", "reference"),
            c.get("resource_pass", "reference"),
            ", ".join(c.get("excluded_nodes", [])) or "—",
            len(c.get("robustness", {}).get("scenarios", [])),
            c.get("task", {}).get("candidate", {}).get("accuracy", "not measured"),
            c.get("error", ""),
        ]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>")
        for case in c.get("robustness", {}).get("scenarios", []):
            values = [
                c["name"],
                case["name"],
                case["fidelity"]["max_relative_l2"],
                case["fidelity"]["min_cosine"],
                case["fidelity"]["exact_outputs_match"],
                case.get("task", {}).get("reference", {}).get("accuracy", "not measured"),
                case.get("task", {}).get("candidate", {}).get("accuracy", "not measured"),
            ]
            stress_rows.append(
                "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in values) + "</tr>"
            )
    stress_table = (
        (
            "<h2>Every declared stress scenario</h2><p>Each candidate is compared with FP32 "
            "on the same perturbed inputs. Reference accuracy can also degrade under stress. "
            "Passing these finite tests does not establish universal robustness.</p>"
            '<div class="scroll" tabindex="0" aria-label="Stress measurements"><table><tr>'
            "<th>Candidate</th><th>Scenario</th><th>Worst relative L2</th><th>Minimum cosine</th>"
            "<th>Discrete outputs match</th><th>FP32 accuracy</th><th>Candidate accuracy</th></tr>"
            + "".join(stress_rows)
            + "</table></div>"
        )
        if stress_rows
        else ""
    )
    reuse_note = (
        "<p><strong>Reused measurements:</strong> This report reselects existing candidates. "
        "No candidate builds or new timing measurements were performed. "
        "Remeasure on new hardware; see report.json for source evidence and changed budgets.</p>"
        if report.get("reselection")
        else ""
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Kerneloom experiment</title><style>body{font:16px system-ui;max-width:1100px;"
        "margin:40px auto;padding:20px;color:#222a30;background:#f8f8f5}"
        "table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #d8dde0;"
        "text-align:left} .scroll{overflow:auto}</style><h1>Kerneloom experiment</h1>"
        f"<p>Selection: <strong>{html.escape(report['selected'] or 'no_feasible_candidate')}</strong></p>"
        f"<p>Selection policy: {html.escape(report.get('settings', {}).get('quality_policy', 'fidelity'))}. Development-set evidence only; not held-out testing "
        "or a general speedup claim. Baseline uses ORT optimizations too.</p>"
        '<div class="scroll" tabindex="0" aria-label="Candidates"><table><tr><th>Candidate</th><th>Status</th><th>Bytes</th>'
        "<th>p50 ms</th><th>Worst round ratio / cap</th><th>Worst relative L2</th><th>Quality gate</th><th>Resource gate</th><th>FP32 exclusions</th><th>Stress scenarios</th><th>Validation accuracy</th><th>Error</th></tr>"
        + "".join(rows)
        + "</table></div>"
        + stress_table
        + reuse_note
        + "<p>See report.json for conditions, hashes, "
        "settings, calibration IDs and environment. Timings exclude frontend processing.</p></html>"
    )


def optimize(
    model_path,
    calibration_manifest,
    validation_manifest,
    destination,
    settings=None,
    *,
    labels=None,
    classification_output=None,
    stress_suite=None,
):
    settings = settings or Settings()
    settings.validate()
    if settings.quality_policy == "classification" and (
        labels is None or classification_output is None
    ):
        raise ContractError(
            "classification selection requires validation labels and classification_output"
        )
    if settings.quality_policy == "fidelity" and (
        labels is not None or classification_output is not None
    ):
        raise ContractError("selection labels require explicit classification quality_policy")

    def measure(sess, data):
        rounds = [
            benchmark(sess, data, settings.repeats, settings.warmup)
            for _ in range(settings.timing_rounds)
        ]
        return {
            **rounds[0],
            "p50_ms": float(np.median([r["p50_ms"] for r in rounds])),
            "p95_ms": float(np.median([r["p95_ms"] for r in rounds])),
            "rounds": rounds,
        }

    info = inspect_model(model_path)
    calibration = Dataset(calibration_manifest, info["inputs"])
    validation = Dataset(validation_manifest, info["inputs"])
    disjoint(calibration, validation)
    suite = load_suite(stress_suite, info["inputs"])
    started = time.perf_counter()
    with output_directory(destination) as root:
        reference_path = root / "reference.onnx"
        shutil.copyfile(model_path, reference_path)
        model = onnx.load(reference_path)
        # Node names are required for precise exclusion recipes.
        used = {n.name for n in model.graph.node if n.name}
        for i, node in enumerate(model.graph.node):
            if not node.name:
                name = f"kerneloom_node_{i}"
                while name in used:
                    name += "_"
                node.name = name
                used.add(name)
        if len({n.name for n in model.graph.node}) != len(model.graph.node):
            raise ContractError("node names must be unique for optimization recipes")
        prepared = root / "prepared.onnx"
        # ORT 1.23.2's ModelProto branch loses the input when both symbolic
        # inference and optimization are skipped. Its file-path branch preserves
        # named nodes and works across the supported runtime versions.
        named_input = root / "_named-input.onnx"
        onnx.save(model, named_input)
        try:
            quant_pre_process(
                str(named_input), str(prepared), skip_optimization=True, skip_symbolic_shape=True
            )
        finally:
            named_input.unlink(missing_ok=True)
        baseline_session = session(reference_path, settings.threads)
        reference_outputs = outputs(baseline_session, validation)
        base = {
            "name": "fp32_reference",
            "status": "ok",
            "size_bytes": reference_path.stat().st_size,
            "sha256": sha256(reference_path),
            "timing": measure(baseline_session, validation),
            "fidelity": fidelity(reference_outputs, reference_outputs, validation.samples),
        }
        if labels is not None:
            base["task"] = classification(
                reference_outputs,
                reference_outputs,
                validation.samples,
                labels,
                classification_output,
            )
        stress = StressEvaluator(
            baseline_session, validation, suite, labels=labels, output=classification_output
        )
        if suite:
            base["robustness"] = stress.evaluate(baseline_session)
        quantizable = [n.name for n in model.graph.node if n.op_type in ("MatMul", "Gemm", "Conv")]
        report = {
            "format_version": 1,
            "kerneloom_version": __version__,
            "settings": asdict(settings),
            "stress_suite": suite,
            "search": {
                "strategy": settings.search_strategy,
                "target_nodes": quantizable,
                "budget": settings.max_candidates,
                "scope": (
                    "algebraic layout and reparameterization candidates plus direct ORT controls"
                    if settings.search_strategy == "algebraic"
                    else "structural low-rank graph rewrites plus direct ORT recipes"
                    if settings.search_strategy in ("structural", "layerwise", "layerwise_random")
                    else "tuned direct ORT recipe grid"
                    if settings.search_strategy == "ort_tuned"
                    else "INT8/FP32 target-node exclusions; no INT4 or FP16 compute"
                ),
            },
            "validation_labels_sha256": sha256(labels) if labels is not None else None,
            "classification_output": classification_output,
            "model": info,
            "calibration": calibration.provenance,
            "validation": validation.provenance,
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
                "provider": "CPUExecutionProvider",
            },
            "baseline": base,
            "candidates": [],
            "selected": None,
            "limitations": [
                "Selection uses the explicitly recorded quality_policy; fidelity and task gates are different.",
                "Validation selects candidates; run independent held-out evaluation.",
                "Calibration strata use input amplitude and boolean-mask coverage.",
                "Timing is local and order-sensitive; no RSS or energy measurement.",
            ],
        }
        if settings.search_strategy in ("layerwise", "layerwise_random"):
            quantizable = [t["name"] for t in factorization_targets(onnx.load(prepared))]
            report["search"]["target_nodes"] = quantizable
        factor_profile = None
        factor_sources = {}
        for name, method, excluded, strategy in recipes(
            quantizable, settings, report["candidates"], base
        ):
            path = root / f"{name}.onnx"
            indices = select(calibration, settings.calibration_count, settings.seed, strategy)
            candidate = {
                "name": name,
                "method": method,
                "recipe_options": options_for(name, settings),
                "excluded_nodes": []
                if method in ("factor_layerwise", "factor_layerwise_int8")
                else excluded,
                **(
                    {"rank_assignment": excluded}
                    if method in ("factor_layerwise", "factor_layerwise_int8")
                    else {}
                ),
                "calibration_strategy": strategy
                if method
                in (
                    "static",
                    "factor_fp32",
                    "factor_int8",
                    "factor_layerwise",
                    "factor_layerwise_int8",
                )
                else None,
                "calibration_ids": [calibration.samples[i]["id"] for i in indices]
                if method
                in (
                    "static",
                    "factor_fp32",
                    "factor_int8",
                    "factor_layerwise",
                    "factor_layerwise_int8",
                )
                else [],
                "status": "failed",
            }
            start = time.perf_counter()
            try:
                source = prepared
                options = candidate["recipe_options"]
                if method in (
                    "factor_fp32",
                    "factor_int8",
                    "factor_layerwise",
                    "factor_layerwise_int8",
                ):
                    if factor_profile is None:
                        profile_start = time.perf_counter()
                        factor_profile = FactorizationProfile(
                            prepared,
                            calibration,
                            indices,
                            method=settings.factorization_method,
                            tokens=settings.factorization_tokens,
                        )
                        report["factorization_profile"] = {
                            "method": settings.factorization_method,
                            "seconds": time.perf_counter() - profile_start,
                            "target_nodes": [t["name"] for t in factor_profile.targets],
                            "calibration_ids": [calibration.samples[i]["id"] for i in indices]
                            if settings.factorization_method == "weighted"
                            else [],
                            "tokens_per_record": settings.factorization_tokens,
                        }
                    energy = (
                        excluded
                        if method in ("factor_layerwise", "factor_layerwise_int8")
                        else options["energy"]
                    )
                    cache_key = (
                        tuple(sorted(energy.items())) if isinstance(energy, dict) else energy
                    )
                    if cache_key not in factor_sources:
                        factor_path = root / f"factor_source_{len(factor_sources)}.onnx"
                        evidence = factor_profile.write(factor_path, energy)
                        factor_sources[cache_key] = (factor_path, evidence)
                    source, evidence = factor_sources[cache_key]
                    candidate["factorization"] = evidence
                if method == "algebraic":
                    candidate["rewrite"] = rewrite(prepared, path, kind=options["rewrite"])
                elif method in ("factor_fp32", "factor_layerwise"):
                    shutil.copyfile(source, path)
                elif method == "fp16_storage":
                    candidate["stored_weight_tensors"] = fp16_weight_storage(prepared, path)
                    candidate["compute_precision"] = (
                        "FP32 restored by Cast; storage-only compression"
                    )
                elif method == "dynamic":
                    quantize_dynamic(
                        prepared,
                        path,
                        weight_type=QuantType.QInt8,
                        op_types_to_quantize=["MatMul", "Gemm"],
                    )
                else:
                    quantize_static(
                        source,
                        path,
                        Reader(calibration, indices),
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8
                        if options.get("activation") == "uint8"
                        else QuantType.QInt8,
                        weight_type=QuantType.QInt8,
                        per_channel=True,
                        op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                        nodes_to_exclude=candidate["excluded_nodes"],
                        reduce_range=options.get("reduce_range", False),
                        calibrate_method={
                            "entropy": CalibrationMethod.Entropy,
                            "percentile": CalibrationMethod.Percentile,
                        }.get(options.get("calibration"), CalibrationMethod.MinMax),
                        extra_options={
                            "CalibPercentile": options.get("percentile", 99.99),
                            "ActivationSymmetric": options.get("activation_symmetric", False),
                        },
                    )
                transformed = onnx.load(path)
                if method not in (
                    "fp16_storage",
                    "factor_fp32",
                    "factor_layerwise",
                    "algebraic",
                ) and not any(
                    n.op_type in ("QuantizeLinear", "DynamicQuantizeLinear", "MatMulInteger")
                    for n in transformed.graph.node
                ):
                    raise ContractError("no quantizable operators transformed")
                candidate["graph_operator_counts"] = {
                    op: sum(n.op_type == op for n in transformed.graph.node)
                    for op in sorted({n.op_type for n in transformed.graph.node})
                }
                candidate["precision_plan"] = {
                    "fp32_exclusions": candidate["excluded_nodes"],
                    "note": "FP32 algebraic graph rewrite; actual kernels depend on target ORT"
                    if method == "algebraic"
                    else "Requested graph exclusions; actual kernels depend on ORT fusion",
                }
                sess = session(path, settings.threads)
                candidate_outputs = outputs(sess, validation)
                candidate.update(
                    size_bytes=path.stat().st_size,
                    sha256=sha256(path),
                    fidelity=fidelity(reference_outputs, candidate_outputs, validation.samples),
                    timing=measure(sess, validation),
                )
                if labels is not None:
                    candidate["task"] = classification(
                        reference_outputs,
                        candidate_outputs,
                        validation.samples,
                        labels,
                        classification_output,
                    )
                if suite:
                    candidate["robustness"] = stress.evaluate(sess)
                candidate["quality_pass"] = quality_pass(candidate, settings)
                candidate["resource_pass"] = resource_pass(candidate, base, settings)
                candidate["status"] = "ok"
            except Exception as error:  # noqa: BLE001 -- isolate backend candidate failures
                candidate.update(status="failed", quality_pass=False, resource_pass=False)
                candidate["error"] = f"{type(error).__name__}: {error}"[:2000]
                path.unlink(missing_ok=True)
            candidate["build_and_evaluate_seconds"] = time.perf_counter() - start
            candidate["search_rank"] = list(rank(candidate, base, settings))
            report["candidates"].append(candidate)
        report["search"]["evaluated_candidates"] = len(report["candidates"])
        report["search"]["elapsed_seconds"] = time.perf_counter() - started
        report["search"]["singleton_probes"] = [
            c["excluded_nodes"][0]
            for c in report["candidates"]
            if c["method"] == "static" and len(c["excluded_nodes"]) == 1
        ]
        report["search"]["stop_reason"] = (
            "candidate_budget"
            if len(report["candidates"]) >= settings.max_candidates
            else "strategy_exhausted"
        )
        report["selected"] = choose(report["candidates"], base, settings)
        report["status"] = "selected" if report["selected"] else "no_feasible_candidate"
        if report["selected"]:
            shutil.copyfile(root / f"{report['selected']}.onnx", root / "selected.onnx")
        write_json(root / "report.json", report)
        (root / "report.html").write_text(report_html(report))
    return report
