"""Freeze all validation-selected arms, including subsequent test failures, for hardware."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "mobile"))
from common import digest, load_bundle, write

from kerneloom.contracts import session

source = ROOT / "artifacts/independent-mhealth-v1"
search = ROOT / "artifacts/independent-mhealth-search-v1"
out = ROOT / "artifacts/mhealth-bundle"
out.mkdir(exist_ok=False)
(out / "models").mkdir()
(out / "data").mkdir()
protocol = json.loads((HERE / "protocol.json").read_text())
bundle = {
    "version": 1,
    "dataset": "mhealth",
    "shape": [1, 23, 128],
    "smoke_only": False,
    "protocol": {
        "rounds": 5,
        "warmup": 50,
        "repeats": 500,
        "quality": {
            "min_accuracy": 0.0,
            **{
                k: protocol["settings"][k]
                for k in ["max_accuracy_drop", "max_macro_f1_drop", "max_class_recall_drop"]
            },
        },
    },
    "cases": [],
    "data": {},
    "files": {},
    "selection": "Host validation selected graphs, no device reselection, host test failures retained",
    "source_protocol_sha256": digest(HERE / "protocol.json"),
}
arrays = {}
for split in ["validation", "test"]:
    arrays[split] = np.load(source / f"{split}.npz")["signal"]
    rel = f"data/{split}.f32"
    arrays[split].astype("<f4").tofile(out / rel)
    samples = json.loads((source / f"{split}.json").read_text())["samples"]
    labels = json.loads((source / f"{split}-labels.json").read_text())["labels"]
    bundle["data"][split] = {
        "file": rel,
        "count": len(samples),
        "labels": [labels[s["id"]][0] for s in samples],
        "sample_ids": [s["id"] for s in samples],
    }
results = json.loads((HERE / "results.json").read_text())
for run in results["runs"]:
    model = f"{run['architecture']}-seed-{run['seed']}"
    for arm in ["reference", *protocol["arms"]]:
        original = (
            source / model / "reference.onnx"
            if arm == "reference"
            else search / f"mhealth-{run['architecture']}-{run['seed']}" / arm / "selected.onnx"
        )
        case = {
            "id": model + "--" + arm,
            "model_name": model,
            "arm": arm,
            "family": "reference" if arm == "reference" else "selected",
            "input": "signal",
            "output": "logits",
            "shape": [1, 23, 128],
            "classes": 12,
            "status": "ready" if original.exists() else "no_selection",
        }
        if original.exists():
            rel = f"models/{case['id']}.onnx"
            shutil.copyfile(original, out / rel)
            case.update(model=rel, sha256=digest(out / rel), size_bytes=original.stat().st_size)
            sess = session(original)
            for split, values in arrays.items():
                predictions = np.concatenate([sess.run(None, {"signal": x})[0] for x in values])
                rel = f"data/{case['id']}-{split}.f32"
                predictions.astype("<f4").tofile(out / rel)
                case[split + "_expected"] = rel
        bundle["cases"].append(case)
for p in out.rglob("*"):
    if p.is_file():
        bundle["files"][str(p.relative_to(out))] = digest(p)
write(out / "manifest.json", bundle)
load_bundle(out)
