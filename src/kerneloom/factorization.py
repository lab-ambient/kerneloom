"""Calibration-weighted low-rank graph rewrites for ONNX CPU deployment.

Uses the established activation-whitened SVD objective. This is not a new SVD
algorithm. Conv1D factors keep stride/dilation/padding in the first factor and
bias in the pointwise factor; all original output bindings remain unchanged.
"""

import copy
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .calibration import select
from .contracts import ContractError, Dataset, inspect_model, session

MAX_COVARIANCE_BYTES = 64 * 1024**2
MAX_PATCH_BYTES = 64 * 1024**2
MAX_DIMENSION = 2048


def _attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def targets(model):
    """Return supported constant-weight linear operators; never guess grouped layouts."""
    weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    result = []
    for index, node in enumerate(model.graph.node):
        if node.op_type not in ("MatMul", "Gemm", "Conv") or len(node.input) < 2:
            continue
        if node.input[0] in weights:
            continue
        weight = weights.get(node.input[1])
        if weight is None or weight.dtype != np.float32 or not np.isfinite(weight).all():
            continue
        attr = _attributes(node)
        if node.op_type == "Conv":
            if (
                weight.ndim != 3
                or attr.get("group", 1) != 1
                or attr.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"")
            ):
                continue
            if any(
                len(attr.get(k, default)) != len(default)
                for k, default in (("pads", [0, 0]), ("strides", [1]), ("dilations", [1]))
            ):
                continue
            matrix = weight.reshape(weight.shape[0], -1).T
        else:
            if weight.ndim != 2 or (node.op_type == "Gemm" and attr.get("transA", 0)):
                continue
            matrix = weight.T if node.op_type == "Gemm" and attr.get("transB", 0) else weight
        m, n = matrix.shape
        if min(m, n) < 4 or max(m, n) > MAX_DIMENSION:
            continue
        result.append(
            {
                "index": index,
                "name": node.name or f"node_{index}",
                "node": node,
                "matrix": matrix.astype(np.float64),
                "attributes": attr,
            }
        )
    return result


def _rows(value, target, tokens):
    node = target["node"]
    if node.op_type != "Conv":
        rows = value.reshape(-1, value.shape[-1])
        if rows.shape[1] != target["matrix"].shape[0]:
            raise ContractError("factorization input channel mismatch")
        return rows[np.linspace(0, len(rows) - 1, min(tokens, len(rows)), dtype=int)].astype(
            np.float64
        )
    attr = target["attributes"]
    kernel = target["matrix"].shape[0] // value.shape[1]
    pads = attr.get("pads", [0, 0])
    stride, dilation = attr.get("strides", [1])[0], attr.get("dilations", [1])[0]
    length = (value.shape[2] + sum(pads) - dilation * (kernel - 1) - 1) // stride + 1
    if length <= 0:
        raise ContractError("empty Conv1D patch set")
    count = min(tokens, length)
    # Bound sampled patches, reshape copies and float64 conversion before allocation.
    # This is an extraction-workspace estimate, not a process peak-RAM guarantee.
    elements = value.shape[0] * count * target["matrix"].shape[0]
    workspace = elements * (2 * value.dtype.itemsize + 8)
    workspace += count * kernel * 25 + (count + kernel) * 8
    if workspace > MAX_PATCH_BYTES:
        raise ContractError("factorization patch workspace exceeds 64 MiB")
    positions = np.linspace(0, length - 1, count, dtype=int) * stride
    indices = positions[:, None] + np.arange(kernel)[None, :] * dilation - pads[0]
    valid = (indices >= 0) & (indices < value.shape[2])
    # Gather only sampled positions; never materialize the fully padded activation.
    patches = np.take(value, np.clip(indices, 0, value.shape[2] - 1), axis=2)
    patches[:, :, ~valid] = 0
    patches = patches.transpose(0, 2, 1, 3)
    return patches.reshape(-1, target["matrix"].shape[0]).astype(np.float64)


def factorize_matrix(weight, covariance, energy, ridge=1e-4):
    """Minimize covariance-weighted reconstruction error at the chosen SVD rank."""
    if (
        isinstance(energy, bool)
        or not isinstance(energy, (int, float))
        or not 0 < energy <= 1
        or not math.isfinite(energy)
    ):
        raise ContractError("retained energy must be in (0, 1]")
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not 0 < ridge <= 1
        or not math.isfinite(ridge)
    ):
        raise ContractError("ridge must be finite in (0, 1]")
    if (
        not isinstance(weight, np.ndarray)
        or weight.ndim != 2
        or min(weight.shape) < 1
        or max(weight.shape) > MAX_DIMENSION
        or weight.dtype.kind != "f"
        or not np.isfinite(weight).all()
    ):
        raise ContractError("factorization needs a finite bounded float matrix")
    weight = weight.astype(np.float64)
    if covariance is not None and (
        not isinstance(covariance, np.ndarray)
        or covariance.shape != (weight.shape[0], weight.shape[0])
        or covariance.dtype.kind != "f"
        or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T, rtol=1e-8, atol=1e-10)
    ):
        raise ContractError("invalid factorization second-moment matrix")
    if covariance is None:
        transform = None
        whitened = weight
    else:
        scale = max(float(np.trace(covariance)) / len(covariance), 1e-12)
        transform = np.linalg.cholesky(covariance + np.eye(len(covariance)) * (ridge * scale))
        whitened = transform.T @ weight
    u, singular, vh = np.linalg.svd(whitened, full_matrices=False)
    total = float(np.square(singular).sum())
    rank = (
        1
        if total == 0
        else min(
            len(singular), int(np.searchsorted(np.cumsum(np.square(singular)) / total, energy)) + 1
        )
    )
    if rank * sum(weight.shape) >= weight.size:
        return None
    a = u[:, :rank] * singular[:rank]
    if transform is not None:
        a = np.linalg.solve(transform.T, a)
    b = vh[:rank]
    a, b = a.astype(np.float32), b.astype(np.float32)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ContractError("non-finite low-rank factors")
    return (
        a,
        b,
        {
            "rank": rank,
            "original_shape": list(weight.shape),
            "weight_parameters_before": int(weight.size),
            "weight_parameters_after": int(a.size + b.size),
            "retained_energy": 1.0
            if total == 0
            else float(np.square(singular[:rank]).sum() / total),
        },
    )


class FactorizationProfile:
    """Collect calibration-only second moments once, reuse across energy candidates."""

    def __init__(self, model_path, dataset, indices, *, method="weighted", tokens=64):
        if method not in ("weighted", "svd"):
            raise ContractError("factorization method must be weighted or svd")
        if type(tokens) is not int or not 1 <= tokens <= 1024:
            raise ContractError("factorization tokens must be an integer in [1, 1024]")
        self.model = onnx.load(model_path)
        self.targets = targets(self.model)
        if not self.targets:
            raise ContractError("no supported constant-weight factorization targets")
        self.method, self.indices = method, list(indices)
        if not self.indices or any(
            type(i) is not int or not 0 <= i < len(dataset.samples) for i in self.indices
        ):
            raise ContractError("invalid factorization calibration indices")
        self.covariances = {t["index"]: None for t in self.targets}
        if method == "svd":
            return
        size = sum(t["matrix"].shape[0] ** 2 * 8 for t in self.targets)
        if size > MAX_COVARIANCE_BYTES:
            raise ContractError("factorization covariance workspace exceeds 64 MiB")
        augmented = onnx.shape_inference.infer_shapes(copy.deepcopy(self.model))
        bindings = {
            v.name: v
            for v in [*augmented.graph.input, *augmented.graph.value_info, *augmented.graph.output]
        }
        names = list(dict.fromkeys(t["node"].input[0] for t in self.targets))
        original_outputs = {v.name for v in augmented.graph.output}
        for name in names:
            if name not in original_outputs:
                value = bindings.get(name)
                if value is None:
                    raise ContractError(f"missing activation shape for factorization: {name}")
                augmented.graph.output.append(copy.deepcopy(value))
        counts = {t["index"]: 0 for t in self.targets}
        for t in self.targets:
            dim = t["matrix"].shape[0]
            self.covariances[t["index"]] = np.zeros((dim, dim), np.float64)
        with tempfile.TemporaryDirectory(prefix="kerneloom-factor-") as folder:
            path = Path(folder) / "activations.onnx"
            onnx.save(augmented, path)
            sess = session(path)
            for index in self.indices:
                values = dict(zip(names, sess.run(names, dataset.feed(index)), strict=True))
                for t in self.targets:
                    rows = _rows(values[t["node"].input[0]], t, tokens)
                    if not np.isfinite(rows).all():
                        raise ContractError("non-finite calibration activation")
                    self.covariances[t["index"]] += rows.T @ rows
                    counts[t["index"]] += len(rows)
        for key, value in self.covariances.items():
            value /= counts[key]

    def write(self, path, energy):
        if isinstance(energy, dict):
            names = {t["name"] for t in self.targets}
            if set(energy) - names:
                raise ContractError("unknown layer in rank allocation")
            if any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1
                for v in energy.values()
            ):
                raise ContractError("invalid per-layer retained energy")
        graph = copy.deepcopy(self.model)
        used = {n for node in graph.graph.node for n in [node.name, *node.input, *node.output]}
        used.update(w.name for w in graph.graph.initializer)
        used.update(
            v.name for v in [*graph.graph.input, *graph.graph.output, *graph.graph.value_info]
        )

        def unique(base):
            name = base
            while name in used:
                name += "_"
            used.add(name)
            return name

        replacement, records = {}, []
        for target in self.targets:
            index, node = target["index"], target["node"]
            if isinstance(energy, dict) and target["name"] not in energy:
                continue
            target_energy = energy[target["name"]] if isinstance(energy, dict) else energy
            factors = factorize_matrix(target["matrix"], self.covariances[index], target_energy)
            if factors is None:
                continue
            a, b, record = factors
            wa, wb, middle = [
                unique(f"kerneloom_rank_{index}_{suffix}") for suffix in ("a", "b", "out")
            ]
            first_name, second_name = (
                unique(f"kerneloom_rank_{index}_first"),
                unique(f"kerneloom_rank_{index}_second"),
            )
            if node.op_type == "Conv":
                weight = next(w for w in graph.graph.initializer if w.name == node.input[1])
                channels, kernel = weight.dims[1:]
                a = a.T.reshape(a.shape[1], channels, kernel)
                b = b.T[:, :, None]
                first = helper.make_node(
                    "Conv", [node.input[0], wa], [middle], name=first_name, **target["attributes"]
                )
                second = helper.make_node(
                    "Conv",
                    [middle, wb, *node.input[2:]],
                    list(node.output),
                    name=second_name,
                    kernel_shape=[1],
                )
            else:
                first = helper.make_node("MatMul", [node.input[0], wa], [middle], name=first_name)
                if node.op_type == "Gemm":
                    attr = dict(target["attributes"], transA=0, transB=0)
                    second = helper.make_node(
                        "Gemm",
                        [middle, wb, *node.input[2:]],
                        list(node.output),
                        name=second_name,
                        **attr,
                    )
                else:
                    second = helper.make_node(
                        "MatMul", [middle, wb], list(node.output), name=second_name
                    )
            graph.graph.initializer.extend(
                [numpy_helper.from_array(a, wa), numpy_helper.from_array(b, wb)]
            )
            replacement[index] = [first, second]
            records.append(dict(node=target["name"], operator=node.op_type, **record))
        if not records:
            raise ContractError(
                "no factorization meets the energy and parameter-reduction requirements"
            )
        nodes = [n for i, node in enumerate(graph.graph.node) for n in replacement.get(i, [node])]
        del graph.graph.node[:]
        graph.graph.node.extend(nodes)
        live = {x for node in nodes for x in node.input} | {v.name for v in graph.graph.output}
        initializers = [w for w in graph.graph.initializer if w.name in live]
        del graph.graph.initializer[:]
        graph.graph.initializer.extend(initializers)
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        return {
            "method": self.method,
            "energy_target": energy,
            "ridge": 1e-4,
            "layers": records,
            "calibration_indices": self.indices if self.method == "weighted" else [],
            "uses_calibration_moments": self.method == "weighted",
            "scope": "approximate graph rewrite, not a guaranteed task-quality or speed improvement",
        }


def factorize(
    model_path,
    calibration_manifest,
    destination,
    *,
    energy=0.99,
    method="weighted",
    count=32,
    seed=0,
):
    """Explicit graph transform; use optimize/evaluate to establish deployment quality."""
    info = inspect_model(model_path)
    data = Dataset(calibration_manifest, info["inputs"])
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise ContractError("factorization output already exists")
    indices = select(data, count, seed)
    profile = FactorizationProfile(model_path, data, indices, method=method)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kerneloom-factor-", dir=path.parent) as folder:
        staged = Path(folder) / "model.onnx"
        evidence = profile.write(staged, energy)
        try:
            os.link(staged, path)
        except FileExistsError as error:
            raise ContractError("factorization output already exists") from error
    return evidence
