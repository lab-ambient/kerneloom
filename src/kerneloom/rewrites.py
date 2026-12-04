"""Opt-in algebraic graph rewrites; floating-point and target quality must be verified.

These use established ONNX identities and cross-layer equalization (Nagel et al.,
ICCV 2019), not a new quantization algorithm. Kernel/layout benefits are measured,
never assumed. External bindings and mathematical receptive fields are preserved.
"""

import copy
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .contracts import ContractError, inspect_model


def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class _Graph:
    def __init__(self, source):
        self.spec = inspect_model(source)
        if self.spec["opsets"].get("", self.spec["opsets"].get("ai.onnx", 0)) < 13:
            raise ContractError("rewrites require ONNX opset 13 or newer")
        self.model = onnx.shape_inference.infer_shapes(onnx.load(source), strict_mode=True)
        self.weights = {w.name: numpy_helper.to_array(w) for w in self.model.graph.initializer}
        self.used = {
            name
            for node in self.model.graph.node
            for name in [node.name, *node.input, *node.output]
        } | set(self.weights)
        self.shapes = {
            v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [
                *self.model.graph.input,
                *self.model.graph.value_info,
                *self.model.graph.output,
            ]
        }

    def name(self, base):
        name = base
        while name in self.used:
            name += "_"
        self.used.add(name)
        return name

    def constant(self, base, array):
        array = np.asarray(array)
        if not np.isfinite(array).all():
            raise ContractError("rewrite produced nonfinite weights")
        name = self.name(base)
        self.model.graph.initializer.append(numpy_helper.from_array(array, name))
        self.weights[name] = array
        return name

    def save(self, output, changes, method):
        if not changes:
            raise ContractError("no supported rewrite target")
        # No original shared initializer is mutated. Remove only unused constants.
        used = {i for n in self.model.graph.node for i in n.input}
        used |= {v.name for v in [*self.model.graph.input, *self.model.graph.output]}
        kept = [w for w in self.model.graph.initializer if w.name in used]
        del self.model.graph.initializer[:]
        self.model.graph.initializer.extend(kept)
        del self.model.graph.value_info[:]
        checked = onnx.shape_inference.infer_shapes(self.model, strict_mode=True)
        onnx.checker.check_model(checked)
        output = Path(output)
        # Validate a complete staging file, then publish without overwriting a
        # concurrent writer or symlink. A failed write leaves no partial output.
        with tempfile.TemporaryDirectory(prefix=".kerneloom-graph-", dir=output.parent) as folder:
            staged = Path(folder) / "model.onnx"
            staged.write_bytes(checked.SerializeToString())
            after = inspect_model(staged)
            if any(after[k] != self.spec[k] for k in ("inputs", "outputs")):
                raise ContractError("rewrite changed external bindings")
            try:
                os.link(staged, output)
            except FileExistsError as error:
                raise ContractError("rewrite output already exists") from error
        return {
            "method": method,
            "changes": changes,
            "scope": "Algebraically equivalent; floating-point rounding and quantization can differ. Requires numerical and labeled target validation. No guaranteed speedup.",
        }


def lift_conv1d(source, output, *, axis=2):
    """Represent each Conv1D as Conv2D, with a singleton height (2) or width (3).

    Local wrappers preserve arbitrary consumers, residual branches, strides,
    groups, dilation and asymmetric explicit padding. No samples are discarded.
    """
    if type(axis) is not int or axis not in (2, 3):
        raise ContractError("singleton axis must be 2 or 3")
    graph = _Graph(source)
    rewritten, changes = [], []
    for original in graph.model.graph.node:
        node = copy.deepcopy(original)
        w = graph.weights.get(node.input[1]) if node.op_type == "Conv" else None
        if w is None or w.ndim != 3 or w.dtype != np.float32:
            rewritten.append(node)
            continue
        attrs = _attrs(node)
        if attrs.get("auto_pad", b"NOTSET") not in (b"", b"NOTSET"):
            raise ContractError("Conv1D lifting requires explicit padding")
        name = node.name or node.output[0]
        axes = graph.constant(name + "_axis", np.array([axis], np.int64))
        x, y = graph.name(name + "_4d_in"), graph.name(name + "_4d_out")
        old_input, old_output = node.input[0], node.output[0]
        node.input[0], node.output[0] = x, y
        node.input[1] = graph.constant(name + "_4d_weight", np.expand_dims(w, axis))
        for key, default in [("kernel_shape", [w.shape[2]]), ("strides", [1]), ("dilations", [1])]:
            value = list(attrs.get(key, default))
            value.insert(axis - 2, 1)
            attrs[key] = value
        left, right = attrs.get("pads", [0, 0])
        attrs["pads"] = [0, left, 0, right] if axis == 2 else [left, 0, right, 0]
        del node.attribute[:]
        node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
        rewritten.extend(
            [
                helper.make_node(
                    "Unsqueeze", [old_input, axes], [x], name=graph.name(name + "_lift")
                ),
                node,
                helper.make_node(
                    "Squeeze", [y, axes], [old_output], name=graph.name(name + "_lower")
                ),
            ]
        )
        changes.append({"node": name, "singleton_axis": axis})
    del graph.model.graph.node[:]
    graph.model.graph.node.extend(rewritten)
    return graph.save(output, changes, "conv1d_to_conv2d")


def pointwise_to_matmul(source, output):
    """Replace ungrouped stride-one, unpadded 1×1 Conv with channel-last MatMul."""
    graph = _Graph(source)
    rewritten, changes = [], []
    for original in graph.model.graph.node:
        node = copy.deepcopy(original)
        w = graph.weights.get(node.input[1]) if node.op_type == "Conv" else None
        attrs = _attrs(node)
        if (
            w is None
            or w.ndim != 3
            or w.shape[2] != 1
            or w.dtype != np.float32
            or attrs.get("group", 1) != 1
            or attrs.get("strides", [1]) != [1]
            or attrs.get("pads", [0, 0]) != [0, 0]
            or attrs.get("auto_pad", b"NOTSET") not in (b"", b"NOTSET")
        ):
            rewritten.append(node)
            continue
        name = node.name or node.output[0]
        x, y = graph.name(name + "_ntc"), graph.name(name + "_product")
        weight = graph.constant(name + "_matrix", w[:, :, 0].T.copy())
        rewritten.extend(
            [
                helper.make_node(
                    "Transpose", [node.input[0]], [x], perm=[0, 2, 1], name=graph.name(name + "_in")
                ),
                helper.make_node("MatMul", [x, weight], [y], name=name),
            ]
        )
        if len(node.input) == 3 and node.input[2]:
            biased = graph.name(name + "_biased")
            rewritten.append(
                helper.make_node(
                    "Add", [y, node.input[2]], [biased], name=graph.name(name + "_bias")
                )
            )
            y = biased
        rewritten.append(
            helper.make_node(
                "Transpose", [y], list(node.output), perm=[0, 2, 1], name=graph.name(name + "_out")
            )
        )
        changes.append({"node": name})
    del graph.model.graph.node[:]
    graph.model.graph.node.extend(rewritten)
    return graph.save(output, changes, "pointwise_conv_to_matmul")


def global_average_pool(source, output):
    """Lower complete spatial ReduceMean to GlobalAveragePool, preserving rank."""
    graph = _Graph(source)
    constants = dict(graph.weights)
    for n in graph.model.graph.node:
        if n.op_type == "Constant" and "value" in _attrs(n):
            constants[n.output[0]] = numpy_helper.to_array(_attrs(n)["value"])
    rewritten, changes = [], []
    for node in graph.model.graph.node:
        attrs = _attrs(node)
        shape = graph.shapes.get(node.input[0], []) if node.input else []
        axes = constants.get(node.input[1]) if len(node.input) > 1 else attrs.get("axes")
        if node.op_type != "ReduceMean" or len(shape) < 3 or axes is None:
            rewritten.append(copy.deepcopy(node))
            continue
        normal = sorted(int(a) % len(shape) for a in axes)
        if normal != list(range(2, len(shape))):
            rewritten.append(copy.deepcopy(node))
            continue
        name = node.name or node.output[0]
        keep = attrs.get("keepdims", 1)
        result = node.output[0] if keep else graph.name(name + "_pooled")
        rewritten.append(
            helper.make_node("GlobalAveragePool", [node.input[0]], [result], name=name)
        )
        if not keep:
            axis_name = graph.constant(name + "_axes", np.array(normal, np.int64))
            rewritten.append(
                helper.make_node(
                    "Squeeze",
                    [result, axis_name],
                    list(node.output),
                    name=graph.name(name + "_squeeze"),
                )
            )
        changes.append({"node": name, "axes": normal})
    del graph.model.graph.node[:]
    graph.model.graph.node.extend(rewritten)
    return graph.save(output, changes, "spatial_mean_to_global_pool")


def equalize_conv_channels(source, output, *, sweeps=3):
    """Positive rescaling across unbranched Conv→[ReLU]→Conv, without data.

    Both convolutions must be ungrouped. Shared parameters are cloned. Branch or
    graph-output intermediates are excluded; rescaling those would alter users.
    """
    if type(sweeps) is not int or not 1 <= sweeps <= 8:
        raise ContractError("equalization sweeps must be 1 to 8")
    graph = _Graph(source)
    nodes = graph.model.graph.node
    consumers = {}
    for i, node in enumerate(nodes):
        for name in node.input:
            consumers.setdefault(name, []).append(i)
    outputs = {v.name for v in graph.model.graph.output}
    pairs = []
    for i, first in enumerate(nodes):
        if first.op_type != "Conv" or _attrs(first).get("group", 1) != 1:
            continue
        current = first.output[0]
        if current in outputs or len(consumers.get(current, [])) != 1:
            continue
        j = consumers[current][0]
        if nodes[j].op_type == "Relu":
            current = nodes[j].output[0]
            if current in outputs or len(consumers.get(current, [])) != 1:
                continue
            j = consumers[current][0]
        second = nodes[j]
        if (
            second.op_type != "Conv"
            or second.input[0] != current
            or _attrs(second).get("group", 1) != 1
        ):
            continue
        w1, w2 = graph.weights.get(first.input[1]), graph.weights.get(second.input[1])
        if w1 is None or w2 is None or w1.dtype != np.float32 or w2.dtype != np.float32:
            continue
        if len(first.input) > 2 and first.input[2] and first.input[2] not in graph.weights:
            continue
        pairs.append((i, j))
    changes = []
    for sweep in range(sweeps):
        for i, j in pairs:
            first, second = nodes[i], nodes[j]
            w1, w2 = graph.weights[first.input[1]], graph.weights[second.input[1]]
            r1 = np.max(np.abs(w1.astype("f8")), axis=tuple(range(1, w1.ndim)))
            r2 = np.max(np.abs(w2.astype("f8")), axis=(0, *range(2, w2.ndim)))
            scale = np.ones_like(r1)
            valid = (r1 > 0) & (r2 > 0)
            scale[valid] = np.clip(np.sqrt(r2[valid] / r1[valid]), 1 / 16, 16)
            first.input[1] = graph.constant(
                first.input[1] + "_equalized",
                (w1 * scale.reshape((-1,) + (1,) * (w1.ndim - 1))).astype("f4"),
            )
            second.input[1] = graph.constant(
                second.input[1] + "_equalized",
                (w2 / scale.reshape((1, -1) + (1,) * (w2.ndim - 2))).astype("f4"),
            )
            if len(first.input) > 2 and first.input[2]:
                first.input[2] = graph.constant(
                    first.input[2] + "_equalized",
                    (graph.weights[first.input[2]] * scale).astype("f4"),
                )
            changes.append(
                {
                    "first": first.name,
                    "second": second.name,
                    "sweep": sweep,
                    "scale_min": float(scale.min()),
                    "scale_max": float(scale.max()),
                }
            )
    return graph.save(output, changes, "cross_layer_equalization")


def fuse_layout_corridors(source, output):
    """Commute ReLU through Squeeze and bypass matching Squeeze→Unsqueeze.

    This preserves branches: only inverse consumers bypass a squeeze; remaining
    rank-three consumers still receive its original value. No hardware-specific
    operator is emitted. The backend may then fuse Conv/ReLU and keep its packed
    layout across consecutive convolutions.
    """
    graph = _Graph(source)
    nodes = [copy.deepcopy(n) for n in graph.model.graph.node]
    outputs = {v.name for v in graph.model.graph.output}
    constants = dict(graph.weights)
    for node in nodes:
        if node.op_type == "Constant" and "value" in _attrs(node):
            constants[node.output[0]] = numpy_helper.to_array(_attrs(node)["value"])

    def axes(node):
        value = constants.get(node.input[1]) if len(node.input) == 2 else _attrs(node).get("axes")
        # Restrict to the explicit singleton insertion axes emitted by lift_conv1d.
        if value is None or np.asarray(value).shape != (1,) or int(value[0]) not in (2, 3):
            return None
        return int(value[0])

    consumers = {}
    producers = {}
    for i, node in enumerate(nodes):
        for name in node.input:
            consumers.setdefault(name, []).append(i)
        for name in node.output:
            producers[name] = i
    changes = []
    for i, node in enumerate(nodes):
        if node.op_type != "Relu":
            continue
        parent_index = producers.get(node.input[0])
        if parent_index is None:
            continue
        parent = nodes[parent_index]
        if parent.op_type != "Squeeze" or axes(parent) is None:
            continue
        if parent.output[0] in outputs or consumers[parent.output[0]] != [i]:
            continue
        shape = graph.shapes.get(parent.input[0], [])
        if len(shape) != 4 or shape[axes(parent)] != 1:
            continue
        lifted = graph.name((node.name or node.output[0]) + "_lifted_relu")
        relu = copy.deepcopy(node)
        relu.input[0], relu.output[0] = parent.input[0], lifted
        squeeze = copy.deepcopy(parent)
        squeeze.input[0], squeeze.output[0] = lifted, node.output[0]
        nodes[parent_index], nodes[i] = relu, squeeze
        changes.append({"kind": "commute_relu", "node": node.name or node.output[0]})
    producers = {name: node for node in nodes for name in node.output}
    aliases = {}
    kept = []
    for node in nodes:
        parent = producers.get(node.input[0]) if node.input else None
        if (
            node.op_type == "Unsqueeze"
            and parent is not None
            and parent.op_type == "Squeeze"
            and axes(node) is not None
            and axes(node) == axes(parent)
            and node.output[0] not in outputs
        ):
            aliases[node.output[0]] = parent.input[0]
            changes.append({"kind": "bypass_inverse", "node": node.name or node.output[0]})
        else:
            kept.append(node)
    for node in kept:
        for i, name in enumerate(node.input):
            while name in aliases:
                name = aliases[name]
            node.input[i] = name
    # Only remove now-unused squeezes. Never erase an original exposed binding.
    used = {name for node in kept for name in node.input} | outputs
    kept = [node for node in kept if node.op_type != "Squeeze" or node.output[0] in used]
    del graph.model.graph.node[:]
    graph.model.graph.node.extend(kept)
    return graph.save(output, changes, "fused_layout_corridors")


def rewrite(source, output, *, kind):
    """Build one opt-in standard-ONNX candidate; call optimize for quality/timing gates.

    Temporary stages are removed even on failure. The caller's output is never
    overwritten. This function alone does not certify task quality or performance.
    """
    if kind not in (
        "layout_h",
        "layout_w",
        "equalized_layout_h",
        "lift_h",
        "lift_w",
        "global_pool",
        "pointwise",
    ):
        raise ContractError("unknown algebraic rewrite")
    with tempfile.TemporaryDirectory(prefix=".kerneloom-rewrite-", dir=Path(output).parent) as temp:
        root = Path(temp)
        if kind in ("global_pool", "pointwise"):
            return (global_average_pool if kind == "global_pool" else pointwise_to_matmul)(
                source, output
            )
        evidence = []
        if kind == "equalized_layout_h":
            equalized = root / "equalized.onnx"
            evidence.append(equalize_conv_channels(source, equalized))
            source = equalized
        lifted = root / "lifted.onnx"
        evidence.append(lift_conv1d(source, lifted, axis=3 if kind.endswith("w") else 2))
        if kind.startswith("lift_"):
            # Reuse the normal guarded publication path, without copying over an output.
            graph = _Graph(lifted)
            graph.save(output, evidence, "algebraic_pipeline")
        else:
            evidence.append(fuse_layout_corridors(lifted, output))
        return {
            "method": kind,
            "stages": evidence,
            "scope": "Algebraic identities; validate floating-point/task quality and benchmark on the deployment target. No guaranteed speedup.",
        }
