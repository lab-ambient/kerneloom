"""Check the GPU wheel on a CPU-only CI worker; do not report GPU performance."""

import importlib.metadata
import json
from pathlib import Path

from kerneloom.backend_benchmark import compare_backends
from kerneloom.backends import BackendConfig
from kerneloom.demo import create_demo

assert importlib.metadata.version("onnxruntime-gpu") == "1.32.0"
try:
    importlib.metadata.version("onnxruntime")
except importlib.metadata.PackageNotFoundError:
    pass
else:
    raise AssertionError("CPU and GPU ORT distributions must not share this environment")
root = Path("gpu-package-contract")
create_demo(root / "data", architecture="conv")
report = compare_backends(
    root / "data/model.onnx",
    root / "data/model.onnx",
    root / "data/test.json",
    root / "report",
    [BackendConfig(backend=b) for b in ("cuda", "cuda_graph", "tensorrt")],
    rounds=3,
    warmup=1,
    repeats=10,
)
assert all(p["status"] == "failed" and not p["comparisons"] for p in report["panels"])
assert all(not arm["timing"] for p in report["panels"] for arm in p["arms"].values())
print(
    json.dumps(
        {
            "isolated_gpu_wheel": "installed",
            "unusable_accelerators_rejected": 3,
            "gpu_hardware_validation": False,
        }
    )
)
