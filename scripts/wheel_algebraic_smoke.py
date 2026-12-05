"""Exercise actual layout candidates from an installed wheel outside the checkout."""

import json
from pathlib import Path

from kerneloom.backend_benchmark import compare_backends
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate

root = Path("algebraic-wheel-demo")
create_demo(root, architecture="conv")
report = optimize(
    root / "model.onnx",
    root / "calibration.json",
    root / "validation.json",
    root / "run",
    Settings(search_strategy="algebraic", max_candidates=19, repeats=5, warmup=2),
)
assert len(report["candidates"]) == 19
layouts = [
    c
    for c in report["candidates"]
    if c["name"] in ("rewrite_layout_h", "rewrite_layout_w") and c["status"] == "ok"
]
assert len(layouts) == 2, "wheel must execute both complete layout pipelines"
assert all(c["rewrite"]["stages"] for c in layouts)
assert all(c["quality_pass"] for c in layouts)
assessment = evaluate(
    root / "model.onnx", root / "run/rewrite_layout_h.onnx", root / "test.json", root / "run"
)
assert assessment["quality_pass"]
assert not list((root / "run").glob(".kerneloom-rewrite-*"))
backend = compare_backends(
    root / "model.onnx",
    root / "run/rewrite_layout_h.onnx",
    root / "test.json",
    root / "backend",
    rounds=3,
    warmup=1,
    repeats=10,
)
assert backend["panels"][0]["status"] == "ok"
assert all(a["placement"]["verified"] for a in backend["panels"][0]["arms"].values())
assert all(
    c["observed_accuracy_preserving_speedup"] is None
    for c in backend["panels"][0]["comparisons"].values()
)
print(json.dumps({"layout_graphs_executed": len(layouts), "selected": report["selected"]}))
