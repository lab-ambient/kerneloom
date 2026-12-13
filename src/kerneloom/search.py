"""Budgeted INT8/FP32 exclusion search; every scored probe consumes the same budget.

Beam expansion uses measured end-output sensitivity, not a Hessian approximation.
It is a heuristic with no global-optimality or research-novelty claim.
"""

import itertools

import numpy as np

from .policy import quality_pass, resource_pass, worst_round_ratio
from .recipes import COMMON, algebraic_recipes, structural_recipes


def quality_loss(candidate, settings):
    """Continuous violation for ranking rejected parents, including worst stress case."""
    cases = [candidate, *candidate.get("robustness", {}).get("scenarios", [])]
    losses = []
    for case in cases:
        f = case["fidelity"]
        if not f["exact_outputs_match"]:
            losses.append(1e12)
        if settings.quality_policy == "fidelity":
            losses.extend(
                [
                    max(0, f["max_relative_l2"] - settings.max_relative_l2)
                    / max(settings.max_relative_l2, 1e-8),
                    max(0, settings.min_cosine - f["min_cosine"])
                    / max(1 - settings.min_cosine, 1e-8),
                ]
            )
        else:
            task = case["task"]
            a, b = task["reference"], task["candidate"]
            for metric, threshold in (
                ("accuracy", settings.max_accuracy_drop),
                ("macro_f1", settings.max_macro_f1_drop),
            ):
                losses.append(max(0, a[metric] - b[metric] - threshold) / max(threshold, 1e-8))
            ca, cb = np.asarray(a["confusion_matrix"]), np.asarray(b["confusion_matrix"])
            support = ca.sum(axis=1)
            if np.any(support == 0):
                losses.append(1e12)
            else:
                drop = (ca.diagonal() - cb.diagonal()) / support
                losses.append(
                    max(0, float(drop.max()) - settings.max_class_recall_drop)
                    / max(settings.max_class_recall_drop, 1e-8)
                )
            if settings.min_accuracy is not None:
                losses.append(
                    max(0, settings.min_accuracy - b["accuracy"])
                    / max(1 - settings.min_accuracy, 1e-8)
                )
    return max(losses, default=0.0)


def rank(candidate, baseline, settings):
    if candidate["status"] != "ok":
        return (2, 1e15, 1e15, candidate["name"])
    loss = quality_loss(candidate, settings)
    size_ratio = candidate["size_bytes"] / baseline["size_bytes"]
    latency_ratio = candidate["timing"]["p50_ms"] / baseline["timing"]["p50_ms"]
    resource_loss = max(0, size_ratio - (1 - settings.min_size_reduction))
    if settings.max_latency_ratio is not None:
        resource_loss += max(0, latency_ratio - settings.max_latency_ratio)
    if settings.max_round_latency_ratio is not None:
        resource_loss += max(
            0, worst_round_ratio(candidate, baseline, settings) - settings.max_round_latency_ratio
        )
    objective = size_ratio if settings.objective == "size" else latency_ratio
    passes = quality_pass(candidate, settings) and resource_pass(candidate, baseline, settings)
    return (0 if passes else 1, loss + resource_loss, objective, candidate["name"])


def recipes(nodes, settings, candidates, baseline):
    """Yield adaptively; caller appends each measured candidate before requesting next."""
    if settings.search_strategy in ("layerwise", "layerwise_random"):
        yield from layerwise_recipes(nodes, settings, candidates, baseline)
        return
    if settings.search_strategy == "algebraic":
        yield from algebraic_recipes(settings)
        return
    if settings.search_strategy in ("structural", "ort_tuned"):
        yield from structural_recipes(settings)
        return
    seeds = [
        ("dynamic_int8", "dynamic", [], "random"),
        ("static_random", "static", [], "random"),
        ("static_stratified", "static", [], "stratified"),
    ]
    if settings.search_strategy == "recipes":
        seeds += [(f"static_exclude_{i}", "static", [n], "stratified") for i, n in enumerate(nodes)]
        if settings.include_fp16_storage:
            seeds.append(("fp16_storage", "fp16_storage", [], "random"))
        yield from seeds[: settings.max_candidates]
        return
    if settings.include_fp16_storage:
        seeds.append(("fp16_storage", "fp16_storage", [], "random"))
    yield from seeds[: settings.max_candidates]
    remaining = settings.max_candidates - len(candidates)
    if remaining <= 0 or len(nodes) < 2:
        return
    seen = {()}
    counter = 0

    def recipe(excluded):
        nonlocal counter
        counter += 1
        seen.add(tuple(sorted(excluded)))
        return (f"mixed_{counter:03d}", "static", sorted(excluded), "stratified")

    if settings.search_strategy == "random":
        rng = np.random.default_rng(settings.seed)
        attempts = 0
        # Bounded rejection sampling, then deterministic completion for small spaces.
        while len(candidates) < settings.max_candidates and attempts < settings.max_candidates * 20:
            attempts += 1
            count = int(rng.integers(1, len(nodes)))
            excluded = tuple(sorted(rng.choice(nodes, count, replace=False).tolist()))
            if excluded not in seen:
                yield recipe(excluded)
        for count in range(1, len(nodes)):
            for excluded in itertools.combinations(sorted(nodes), count):
                if len(candidates) >= settings.max_candidates:
                    return
                if excluded not in seen:
                    yield recipe(excluded)
        return

    # Reserve approximately half the remaining budget for joint assignments.
    probes = min(len(nodes), max(1, remaining // 2)) if len(nodes) > 2 else len(nodes)
    for node in nodes[:probes]:
        if len(candidates) >= settings.max_candidates:
            return
        yield recipe([node])
    parents = [c for c in candidates if c["method"] == "static" and c["excluded_nodes"]]
    ordered = sorted(parents, key=lambda c: rank(c, baseline, settings))
    priority = [c["excluded_nodes"][0] for c in ordered]
    priority += [n for n in nodes if n not in priority]
    width = 1 if settings.search_strategy == "greedy" else settings.beam_width
    for depth in range(2, len(nodes)):
        parents = sorted(parents, key=lambda c: rank(c, baseline, settings))[:width]
        start = len(candidates)
        # Round-robin parents so one branch does not monopolize a partial level.
        for node in priority:
            for parent in parents:
                excluded = tuple(sorted(set(parent["excluded_nodes"]) | {node}))
                if len(candidates) >= settings.max_candidates:
                    return
                if len(excluded) != depth or excluded in seen:
                    continue
                yield recipe(excluded)
        parents = candidates[start:]
        if not parents:
            return


def layerwise_recipes(nodes, settings, candidates, baseline):
    """Bounded validation-guided coordinate search; every probe consumes budget.

    Leave omitted layers exactly unchanged. Keep the six direct ORT controls.
    No test inputs or labels enter this generator.
    """
    for name, method, _ in COMMON[: settings.max_candidates]:
        yield name, method, [], "stratified"
    seen = set()
    counter = 0
    # First identify independently useful compressions, then compose measured
    # parents. No unmeasured sensitivity probes outside the reported budget.
    levels = sorted(settings.factorization_energies, reverse=settings.layerwise_int8)
    method = "factor_layerwise_int8" if settings.layerwise_int8 else "factor_layerwise"
    if settings.search_strategy == "layerwise_random":
        rng = np.random.default_rng(settings.seed)
        for index in range(settings.max_candidates - len(candidates)):
            allocation = {
                node: levels[choice - 1]
                for node in nodes
                if (choice := int(rng.integers(len(levels) + 1))) > 0
            }
            if not allocation and nodes:
                allocation[nodes[0]] = levels[0]
            yield f"layerwise_random_{index:03d}", method, allocation, "stratified"
        return
    pending = [{node: energy} for energy in levels for node in nodes]
    while pending and len(candidates) < settings.max_candidates:
        assignment = pending.pop(0)
        key = tuple(sorted(assignment.items()))
        if key in seen:
            continue
        seen.add(key)
        counter += 1
        yield f"layerwise_{counter:03d}", method, assignment, "stratified"
        measured = [c for c in candidates if c.get("rank_assignment") and c["status"] == "ok"]
        # After one sweep, prioritize combinations from the best measured parent.
        if counter >= len(nodes) and measured:
            parent = min(measured, key=lambda c: rank(c, baseline, settings))["rank_assignment"]
            extensions = [
                {**parent, node: energy}
                for energy in levels
                for node in nodes
                if parent.get(node) != energy
            ]
            pending = [a for a in extensions if tuple(sorted(a.items())) not in seen] + pending
