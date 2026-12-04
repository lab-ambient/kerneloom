"""Portable, hash-checked experiment bundles; no device performance assumptions."""

import hashlib
import json
import os
import platform
import re
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        stream.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def safe_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("invalid bundle path")
    if Path(relative).is_absolute() or any(p in ("", ".", "..") for p in relative.split("/")):
        raise ValueError("invalid bundle path")
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("bundle path escapes root")
    return path


def load_bundle(root):
    root = Path(root)
    obj = json.loads((root / "manifest.json").read_text())
    if obj["version"] != 1 or not obj["cases"]:
        raise ValueError("unsupported or empty bundle")
    for rel, sha in obj["files"].items():
        path = safe_path(root, rel)
        if path.stat().st_size > 512 * 1024**2 or digest(path) != sha:
            raise ValueError(f"bundle hash/size mismatch: {rel}")
    shape = obj["shape"]
    if (
        not shape
        or len(shape) > 8
        or shape[0] != 1
        or any(type(n) is not int or n < 1 for n in shape)
        or np.prod(shape, dtype=object) > 2**20
    ):
        raise ValueError("invalid bundle shape")
    for key, low, high in [("rounds", 1, 20), ("warmup", 0, 10000), ("repeats", 1, 10000)]:
        value = obj["protocol"][key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError("unbounded timing protocol")
    identifiers = set()
    for case in obj["cases"]:
        if not isinstance(case["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", case["id"]):
            raise ValueError("invalid case ID")
        if case["id"] in identifiers:
            raise ValueError("duplicate case ID")
        identifiers.add(case["id"])
        if case["status"] != "ready":
            continue
        for key in ("model", "validation_expected", "test_expected"):
            if case[key] not in obj["files"]:
                raise ValueError("unhashed case file")
        shape = case["shape"]
        if shape != obj["shape"]:
            raise ValueError("case/bundle shape mismatch")
        for split in ("validation", "test"):
            expected = obj["data"][split]["count"] * case["classes"] * 4
            if safe_path(root, case[f"{split}_expected"]).stat().st_size != expected:
                raise ValueError("expected output byte count mismatch")
        if not shape or shape[0] != 1 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("invalid input shape")
        if np.prod(shape, dtype=object) > 2**20 or not 1 < case["classes"] <= 1024:
            raise ValueError("unbounded shape/classes")
    for split in ("validation", "test"):
        data = obj["data"][split]
        if data["file"] not in obj["files"] or not 1 <= data["count"] <= 10000:
            raise ValueError("unhashed/unbounded data")
        if len(data["labels"]) != data["count"]:
            raise ValueError("label count mismatch")
        expected = data["count"] * int(np.prod(obj["shape"])) * 4
        if safe_path(root, data["file"]).stat().st_size != expected:
            raise ValueError("input byte count mismatch")
    return obj


def inputs(root, bundle, split):
    item = bundle["data"][split]
    data = np.fromfile(safe_path(root, item["file"]), dtype="<f4")
    data = data.reshape(item["count"], *bundle["shape"])
    if not np.isfinite(data).all():
        raise ValueError("non-finite inputs")
    return data


def metrics(labels, predictions, classes):
    y, p = np.asarray(labels), np.asarray(predictions)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("prediction count mismatch")
    if any(a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= classes) for a in (y, p)):
        raise ValueError("invalid class indices")
    matrix = np.bincount(y * classes + p, minlength=classes**2).reshape(classes, classes)
    support, called = matrix.sum(1), matrix.sum(0)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(classes), where=support > 0)
    f1 = np.divide(
        2 * matrix.diagonal(), support + called, out=np.zeros(classes), where=(support + called) > 0
    )
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "recall": recall.tolist(),
        "confusion": matrix.tolist(),
    }


def quality(candidate, reference, policy):
    return bool(
        candidate["accuracy"] >= policy["min_accuracy"]
        and reference["accuracy"] - candidate["accuracy"] <= policy["max_accuracy_drop"] + 1e-12
        and reference["macro_f1"] - candidate["macro_f1"] <= policy["max_macro_f1_drop"] + 1e-12
        and max(np.array(reference["recall"]) - candidate["recall"])
        <= policy["max_class_recall_drop"] + 1e-12
    )


def environment():
    """Record host CPU identity/ISA so virtualized kernel differences can be audited."""
    obj = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            key = key.strip()
            if key in ("model name", "flags", "Features", "Hardware") and key not in obj:
                obj[key] = value.strip()
    return obj
