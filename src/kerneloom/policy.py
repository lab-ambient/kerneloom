"""Explicit, predeclared acceptance policies for deployment experiments."""

import numpy as np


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


def resource_pass(candidate, baseline, settings):
    if settings.max_latency_ratio is not None and (
        candidate["timing"]["p50_ms"] > baseline["timing"]["p50_ms"] * settings.max_latency_ratio
    ):
        return False
    return settings.min_size_reduction == 0 or candidate["size_bytes"] <= baseline["size_bytes"] * (
        1 - settings.min_size_reduction
    )
