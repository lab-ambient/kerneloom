"""Exercise actual layout candidates from an installed wheel outside the checkout."""

import json
from pathlib import Path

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
print(json.dumps({"layout_graphs_executed": len(layouts), "selected": report["selected"]}))
