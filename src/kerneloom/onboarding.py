"""Local installation checks and an end-to-end synthetic first run."""

import platform
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from . import __version__
from .contracts import ContractError, output_directory, session, write_json
from .demo import create_demo
from .engine import Settings, optimize
from .evaluation import evaluate


def doctor():
    """Test an actual CPU inference, rather than only reporting imports."""
    binding = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])], "doctor", [binding], [output]
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    with tempfile.TemporaryDirectory(prefix="kerneloom-doctor-") as directory:
        path = Path(directory) / "check.onnx"
        onnx.save(model, path)
        value = np.array([[1.0, -2.0]], dtype=np.float32)
        result = session(path).run(None, {"x": value})[0]
        if not np.array_equal(result, value):
            raise ContractError("CPU inference self-test returned incorrect values")
    return {
        "status": "ok",
        "kerneloom": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider",
        "available_providers": ort.get_available_providers(),
        "accelerator_validation": "not_run; provider registration is not execution proof",
        "self_test": "passed",
        "scope": "CPU installation check; not a model benchmark",
    }


def demo_run(destination, architecture="mlp", *, mixed_precision=False):
    """Leave a complete first-run directory, or no directory on failure."""
    with output_directory(destination) as root:
        fixture = create_demo(root / "data", architecture)
        suite_path = None
        if mixed_precision:
            suite_path = root / "stress.json"
            write_json(
                suite_path,
                {
                    "version": 1,
                    "seed": 7,
                    "scenarios": [
                        {
                            "name": "noise",
                            "transforms": [{"input": "signal", "kind": "noise", "amount": 0.05}],
                        },
                        {
                            "name": "offset",
                            "transforms": [{"input": "signal", "kind": "offset", "amount": 0.1}],
                        },
                        {
                            "name": "missing_channel",
                            "transforms": [
                                {
                                    "input": "signal",
                                    "kind": "dropout",
                                    "axis": 2,
                                    "indices": [0],
                                    "fill": 0,
                                }
                            ],
                        },
                    ],
                },
            )
        report = optimize(
            fixture / "model.onnx",
            fixture / "calibration.json",
            fixture / "validation.json",
            root / "run",
            Settings(search_strategy="beam", max_candidates=12) if mixed_precision else None,
            stress_suite=suite_path,
        )
        if report["selected"]:
            result = evaluate(
                fixture / "model.onnx",
                root / "run" / "selected.onnx",
                fixture / "test.json",
                root / "run",
            )
            write_json(root / "evaluation.json", result)
    return {
        "created": str(destination),
        "synthetic": True,
        "status": report["status"],
        "selected": report["selected"],
        "report": str(Path(destination) / "run" / "report.html"),
        "evaluation": str(Path(destination) / "evaluation.json") if report["selected"] else None,
        "scope": "Untrained synthetic graph; not a sensor accuracy benchmark",
    }
