"""Evidence-based graph checks, independent of model brand or pretrained provenance."""

from collections import Counter

import onnx

from .contracts import Dataset, inspect_model, session
from .factorization import targets
from .metrics import outputs


def model_compatibility(model, data=None):
    """Load a supported graph, inventory recipe targets, optionally execute supplied data.

    A graph loading successfully says nothing about task accuracy, candidate quality,
    pretrained checkpoints, or other versions of the same architecture.
    """
    info = inspect_model(model)
    graph = onnx.load(model, load_external_data=False).graph
    counts = Counter(node.op_type for node in graph.node)
    backend = session(model)
    target_operators = {
        "dynamic_int8": {"MatMul", "Gemm"},
        "static_qdq_int8": {"MatMul", "Gemm", "Conv"},
    }
    recipes = {
        name: {
            "target_nodes": [
                {"index": i, "name": node.name or None, "operator": node.op_type}
                for i, node in enumerate(graph.node)
                if node.op_type in operators
            ],
            "untargeted_operator_counts": {
                k: counts[k] for k in sorted(counts) if k not in operators
            },
            "scope": "Recipe eligibility only; transformation, quality and resource benefit require optimize",
        }
        for name, operators in target_operators.items()
    }
    structural = targets(onnx.load(model))
    execution = {"status": "not_run", "reason": "provide data to test real model inputs"}
    if data:
        dataset = Dataset(data, info["inputs"])
        actual = outputs(backend, dataset)
        execution = {
            "status": "passed",
            "samples": len(actual),
            "data": dataset.provenance,
            "scope": "FP32 execution and finite outputs; no task accuracy claim",
        }
    return {
        "model": info,
        "operator_counts": dict(sorted(counts.items())),
        "runtime_load": "passed",
        "provider": "CPUExecutionProvider",
        "execution": execution,
        "recipes": recipes,
        "factorization": {
            "target_nodes": [
                {
                    "name": t["name"],
                    "operator": t["node"].op_type,
                    "matrix_shape": list(t["matrix"].shape),
                }
                for t in structural
            ],
            "scope": "constant-weight MatMul/Gemm and group-1 Conv1D; ranks require calibration and evaluation",
        },
        "limitations": [
            "Architecture names do not establish compatibility; this checks the supplied graph only.",
            "Recurrent LSTM/GRU/RNN nodes are not quantized by the current recipes.",
            "Unsupported external data, control flow, custom domains and dynamic shapes are rejected.",
            "No pretrained weights or training data are verified by this command.",
        ],
    }
