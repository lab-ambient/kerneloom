"""Explicit direct-ORT reference grid and structural compression candidate plans."""

# Shared six candidates make the baseline portion identical across all three arms.
COMMON = [
    ("dynamic_int8", "dynamic", {}),
    ("fp16_storage", "fp16_storage", {}),
    ("ort_s8_minmax", "static", {}),
    ("ort_u8_minmax", "static", {"activation": "uint8"}),
    ("ort_s8_entropy", "static", {"calibration": "entropy"}),
    ("ort_s8_percentile", "static", {"calibration": "percentile", "percentile": 99.99}),
]
EXTRA_ORT = [
    ("ort_u8_entropy", "static", {"activation": "uint8", "calibration": "entropy"}),
    (
        "ort_u8_percentile",
        "static",
        {"activation": "uint8", "calibration": "percentile", "percentile": 99.99},
    ),
    ("ort_s8_percentile_999", "static", {"calibration": "percentile", "percentile": 99.9}),
    (
        "ort_u8_percentile_999",
        "static",
        {"activation": "uint8", "calibration": "percentile", "percentile": 99.9},
    ),
    ("ort_s8_reduced", "static", {"reduce_range": True}),
    ("ort_s8_symmetric", "static", {"activation_symmetric": True}),
]


def structural_recipes(settings):
    seeds = [(name, method, [], "stratified") for name, method, _ in COMMON]
    if settings.search_strategy == "ort_tuned":
        seeds += [(name, method, [], "stratified") for name, method, _ in EXTRA_ORT]
    else:
        for index, _ in enumerate(settings.factorization_energies):
            seeds.extend(
                [
                    (f"factor_{index}_fp32", "factor_fp32", [], "stratified"),
                    (f"factor_{index}_int8", "factor_int8", [], "stratified"),
                ]
            )
    return seeds[: settings.max_candidates]


def options_for(name, settings):
    if name.startswith("rewrite_") and name.removeprefix("rewrite_") in ALGEBRAIC:
        return {"rewrite": name.removeprefix("rewrite_")}
    for recipe_name, _, options in [*COMMON, *EXTRA_ORT]:
        if name == recipe_name:
            return dict(options)
    if name.startswith("factor_"):
        index = int(name.split("_")[1])
        return {
            "energy": settings.factorization_energies[index],
            "factorization": settings.factorization_method,
        }
    return {}


ALGEBRAIC = (
    "layout_h",
    "layout_w",
    "equalized_layout_h",
    "lift_h",
    "lift_w",
    "global_pool",
    "pointwise",
)


def algebraic_recipes(settings):
    """Keep direct controls in the same budget; failures consume an attempt."""
    early = {"dynamic_int8", "ort_s8_minmax", "ort_u8_minmax"}
    direct = [(name, method, [], "stratified") for name, method, _ in [*COMMON, *EXTRA_ORT]]
    seeds = [row for row in direct if row[0] in early]
    seeds += [("rewrite_" + kind, "algebraic", [], "random") for kind in ALGEBRAIC]
    seeds += [row for row in direct if row[0] not in early]
    return seeds[: settings.max_candidates]
