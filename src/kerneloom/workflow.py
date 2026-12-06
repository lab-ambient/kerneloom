"""One explicit configuration, split preflight, selection, then held-out evaluation."""

from itertools import combinations
from pathlib import Path

from .contracts import (
    ContractError,
    Dataset,
    disjoint,
    inspect_model,
    output_directory,
    read_json,
    session,
    sha256,
    write_json,
)
from .engine import Settings, optimize
from .evaluation import evaluate
from .tasks import MAX_CONFUSION_CELLS


def preflight(config_path):
    path = Path(config_path).resolve()
    config = read_json(path)
    required = {"version", "model", "calibration", "validation", "test"}
    optional = {"settings", "validation_labels", "test_labels", "classification_output"}
    if (
        not isinstance(config, dict)
        or not required <= set(config)
        or set(config) - required - optional
        or type(config["version"]) is not int
        or config["version"] != 1
    ):
        raise ContractError(
            "workflow requires version 1, model, calibration, validation, test; unknown keys rejected"
        )
    paths = {}
    for key in (required - {"version"}) | (set(config) & {"validation_labels", "test_labels"}):
        if not isinstance(config[key], str) or not config[key]:
            raise ContractError(f"{key} must be a nonempty file path")
        paths[key] = (path.parent / config[key]).resolve()
    if not isinstance(config.get("settings", {}), dict):
        raise ContractError("settings must be an object")
    settings = Settings(**config.get("settings", {}))
    settings.validate()
    classification = settings.quality_policy == "classification"
    if classification != all(
        k in config for k in ("validation_labels", "test_labels", "classification_output")
    ) or (
        not classification
        and any(k in config for k in ("validation_labels", "test_labels", "classification_output"))
    ):
        raise ContractError(
            "classification policy requires both label manifests and an explicit output; fidelity accepts neither"
        )
    model = inspect_model(paths["model"])
    session(paths["model"])  # actual backend load; no held-out predictions before selection
    datasets = {
        role: Dataset(paths[role], model["inputs"])
        for role in ("calibration", "validation", "test")
    }
    for a, b in combinations(datasets, 2):
        try:
            disjoint(datasets[a], datasets[b])
        except ContractError as exc:
            raise ContractError(f"{a}/{b} split preflight: {exc}") from exc
    if classification:
        output = config["classification_output"]
        if not isinstance(output, str) or output not in model["outputs"]:
            raise ContractError("classification output not found")
        spec = model["outputs"][output]
        shape = spec["shape"]
        if spec["dtype"] != "float32" or len(shape) != 2 or shape[1] < 2:
            raise ContractError("classification requires float32 [batch, classes>=2]")
        for role in ("validation", "test"):
            samples = datasets[role].samples
            labels = read_json(paths[role + "_labels"])
            if (
                not isinstance(labels, dict)
                or set(labels) != {"version", "labels"}
                or type(labels["version"]) is not int
                or labels["version"] != 1
                or not isinstance(labels["labels"], dict)
                or set(labels["labels"]) != {s["id"] for s in samples}
            ):
                raise ContractError(f"{role} labels must exactly match sample IDs (version 1)")
            if (
                shape[1] ** 2 * 2 * (1 + len({s["condition"] for s in samples}))
                > MAX_CONFUSION_CELLS
            ):
                raise ContractError("classification confusion matrices exceed output budget")
            for truth in labels["labels"].values():
                if (
                    not isinstance(truth, list)
                    or len(truth) != shape[0]
                    or any(type(v) is not int or not 0 <= v < shape[1] for v in truth)
                ):
                    raise ContractError(f"{role} labels require batch-length integer class indices")
    evidence = {
        "status": "preflight_passed",
        "config_sha256": sha256(path),
        "files": {
            key: {"path": str(value), "sha256": sha256(value)} for key, value in paths.items()
        },
        "splits": {role: ds.provenance for role, ds in datasets.items()},
        "held_out_predictions": "not_run",
        "settings": config.get("settings", {}),
    }
    return config, paths, settings, evidence


def workflow(config_path, destination=None):
    config, paths, settings, evidence = preflight(config_path)
    if destination is None:
        return evidence
    with output_directory(destination) as root:
        write_json(root / "preflight.json", evidence)
        report = optimize(
            paths["model"],
            paths["calibration"],
            paths["validation"],
            root / "run",
            settings,
            labels=paths.get("validation_labels"),
            classification_output=config.get("classification_output"),
        )
        result = {
            "status": report["status"],
            "selected": report["selected"],
            "held_out": "not_run_no_selection",
        }
        if report["selected"]:
            held_out = evaluate(
                paths["model"],
                root / "run/selected.onnx",
                paths["test"],
                root / "run",
                labels=paths.get("test_labels"),
                classification_output=config.get("classification_output"),
            )
            write_json(root / "evaluation.json", held_out)
            result["held_out"] = "passed" if held_out["quality_pass"] else "failed"
        write_json(root / "workflow.json", result)
    return {**result, "directory": str(destination)}
