"""Explicit, predeclared acceptance policies for deployment experiments."""

import math

import numpy as np

from .contracts import ContractError


def quality_pass(candidate, settings):
    """Every declared stress scenario must pass; clean accuracy cannot hide failures."""
    return clean_quality_pass(candidate, settings) and all(
        clean_quality_pass(case, settings)
        for case in candidate.get("robustness", {}).get("scenarios", [])
    )


def clean_quality_pass(candidate, settings):
    metrics = candidate["fidelity"]
    if not metrics["exact_outputs_match"]:
        return False
    if settings.quality_policy == "fidelity":
        return (
            metrics["max_relative_l2"] <= settings.max_relative_l2
            and metrics["min_cosine"] >= settings.min_cosine
        )
    task = candidate.get("task")
    if task is None:
        return False
    reference, target = task["reference"], task["candidate"]
    if settings.min_accuracy is not None and target["accuracy"] < settings.min_accuracy:
        return False
    a, b = np.asarray(reference["confusion_matrix"]), np.asarray(target["confusion_matrix"])
    support = a.sum(axis=1)
    # An absent validation class cannot establish preservation of that class.
    if np.any(support == 0):
        return False
    recall_drop = (a.diagonal() - b.diagonal()) / support
    return bool(
        reference["accuracy"] - target["accuracy"] <= settings.max_accuracy_drop + 1e-12
        and reference["macro_f1"] - target["macro_f1"] <= settings.max_macro_f1_drop + 1e-12
        and np.max(recall_drop) <= settings.max_class_recall_drop + 1e-12
    )


def worst_round_ratio(candidate, baseline, settings):
    """Compare matching positions, without implying simultaneous measurement."""
    vectors = []
    for item in (candidate, baseline):
        rounds = item["timing"].get("rounds")
        if not isinstance(rounds, list) or len(rounds) != settings.timing_rounds:
            raise ContractError("Incomplete timing rounds for per-round budget")
        values = []
        for row in rounds:
            value = row.get("p50_ms") if isinstance(row, dict) else None
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ContractError("Each round requires a positive finite p50_ms")
            values.append(value)
        vectors.append(values)
    return max(a / b for a, b in zip(*vectors, strict=True))


def resource_pass(candidate, baseline, settings):
    limit = settings.max_round_latency_ratio
    if limit is not None and worst_round_ratio(candidate, baseline, settings) > limit:
        return False
    if settings.max_latency_ratio is not None and (
        candidate["timing"]["p50_ms"] > baseline["timing"]["p50_ms"] * settings.max_latency_ratio
    ):
        return False
    return settings.min_size_reduction == 0 or candidate["size_bytes"] <= baseline["size_bytes"] * (
        1 - settings.min_size_reduction
    )
