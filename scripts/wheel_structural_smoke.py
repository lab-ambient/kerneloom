"""Run with an installed wheel from outside the checkout; no local package imports."""

import json
from pathlib import Path

from kerneloom.demo import create_demo
from kerneloom.engine import Settings, optimize

root = Path("structural-wheel-demo")
create_demo(root, architecture="tcn")
report = optimize(
    root / "model.onnx",
    root / "calibration.json",
    root / "validation.json",
    root / "run",
    Settings(search_strategy="structural", max_candidates=12, repeats=5, warmup=2),
)
assert len(report["candidates"]) == 12
factors = [
    c for c in report["candidates"] if c["name"].startswith("factor_") and c["status"] == "ok"
]
assert factors, "installed wheel must build and execute an actual factor graph"
assert all(c["factorization"]["layers"] for c in factors)
print(json.dumps({"factor_graphs_executed": len(factors), "selected": report["selected"]}))
