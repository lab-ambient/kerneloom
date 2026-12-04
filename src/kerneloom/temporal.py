"""Validation-gated temporal thinning of globally pooled Conv1D classifier tails.

This is an approximate graph rewrite, not an accuracy-preserving identity or a new
sampling algorithm. It evaluates fewer temporal positions without adding ONNX
operators; actual runtime kernels must be inspected on the target backend. Never apply to dense temporal outputs or unverified branching graphs.
"""

import copy
from pathlib import Path

import onnx
from onnx import helper, numpy_helper

from .contracts import ContractError, inspect_model


def thin_temporal_tail(model_path, output_path, *, factor=2):
    """Increase the terminal Conv1D stride before a pointwise/temporal-mean tail.

    Only a unique Conv -> optional Relu -> ReduceMean(last axis) path is supported.
    Existing convolution positions 0, factor, 2*factor, ... are retained. Weights,
    input sampling, input/output bindings and classifier classes are unchanged.
    The averaging approximation MUST be checked against labeled validation data.
    """
    if type(factor) is not int or factor not in (2, 4):
        raise ContractError("temporal factor must be 2 or 4")
    original = inspect_model(model_path)
    model = onnx.shape_inference.infer_shapes(onnx.load(model_path), strict_mode=True)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    constants = dict(weights)
    producers = {name: n for n in model.graph.node for name in n.output}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(a.t)
    outputs = {v.name for v in model.graph.output}
    matches = []
    for mean in model.graph.node:
        if mean.op_type != "ReduceMean":
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in mean.attribute}
        axes = constants.get(mean.input[1]) if len(mean.input) == 2 else attrs.get("axes")
        if axes is None or list(axes) not in ([-1], [2]):
            continue
        current = mean.input[0]
        # Only elementwise ReLU is supported. Other activations need separate validation.
        before = producers.get(current)
        if before is not None and before.op_type == "Relu":
            if len(consumers.get(current, [])) != 1 or current in outputs:
                continue
            current = before.input[0]
            before = producers.get(current)
        if before is None or before.op_type != "Conv":
            continue
        conv = before
        shape = shapes.get(current, [])
        weight = weights.get(conv.input[1]) if len(conv.input) >= 2 else None
        if (
            len(shape) != 3
            or shape[-1] < factor * 2
            or weight is None
            or weight.ndim != 3
            or len(consumers.get(current, [])) != 1
            or current in outputs
        ):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b""):
            continue
        stride = attrs.get("strides", [1])
        if len(stride) != 1 or stride[0] < 1:
            continue
        matches.append((conv, shape, weight, stride[0]))
    if len(matches) != 1:
        raise ContractError("requires exactly one unbranched Conv1D/Relu/temporal-mean tail")
    conv, shape, weight, stride = matches[0]
    name = conv.name or conv.output[0]
    attrs = [copy.deepcopy(a) for a in conv.attribute if a.name != "strides"]
    attrs.append(helper.make_attribute("strides", [stride * factor]))
    del conv.attribute[:]
    conv.attribute.extend(attrs)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    output_path = Path(output_path)
    if output_path.exists() or output_path.is_symlink():
        raise ContractError("temporal output already exists")
    onnx.save(model, output_path)
    try:
        updated = inspect_model(output_path)
        if updated["inputs"] != original["inputs"] or updated["outputs"] != original["outputs"]:
            raise ContractError("temporal rewrite changed external tensor bindings")
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    old_positions = shape[-1]
    new_positions = (old_positions + factor - 1) // factor
    mac_per_position = int(weight.size) * shape[0]
    return {
        "method": "terminal_temporal_thinning",
        "node": name,
        "factor": factor,
        "stride_before": stride,
        "stride_after": stride * factor,
        "positions_before": old_positions,
        "positions_after": new_positions,
        "terminal_conv_macs_before": mac_per_position * old_positions,
        "terminal_conv_macs_after": mac_per_position * new_positions,
        "parameter_count_change": 0,
        "additional_graph_node_count": 0,
        "quality_guarantee": False,
        "scope": "Approximate globally pooled temporal classification only; requires labeled quality validation. Not valid for dense events or localization.",
    }
