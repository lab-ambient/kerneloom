"""Portable FP16 weight storage with explicit FP32 compute restoration.

This is a standard precision/storage tradeoff, not a new inference kernel. ORT may fold
constant casts during load; model-only RAM and startup cost are not assumed to improve.
"""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .contracts import ContractError


def fp16_weight_storage(source, destination):
    model = onnx.load(source, load_external_data=False)
    eligible = {
        node.input[1]
        for node in model.graph.node
        if node.op_type in ("MatMul", "Gemm", "Conv") and len(node.input) >= 2
    }
    used = {v for node in model.graph.node for v in (*node.input, *node.output)}
    used.update(t.name for t in model.graph.initializer)
    casts, count = [], 0
    for tensor in model.graph.initializer:
        if tensor.name not in eligible or tensor.data_type != TensorProto.FLOAT:
            continue
        original = numpy_helper.to_array(tensor)
        if original.size < 256:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            packed = original.astype(np.float16)
        if not np.isfinite(packed).all():
            raise ContractError("weights exceed finite FP16 storage range")
        name = tensor.name
        stored = name + "_kerneloom_fp16"
        while stored in used:
            stored += "_"
        used.add(stored)
        tensor.CopyFrom(numpy_helper.from_array(packed, stored))
        casts.append(helper.make_node("Cast", [stored], [name], to=TensorProto.FLOAT))
        count += 1
    if not count:
        raise ContractError("no eligible constant weights for FP16 storage")
    nodes = [*casts, *model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    return count
