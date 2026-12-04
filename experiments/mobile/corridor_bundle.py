"""Append a validation-gated fusion variant without replacing frozen controls."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from common import digest, inputs, load_bundle, metrics, quality, write
from lowlevel import logits, timed
from refine import conditions

from kerneloom.contracts import output_directory, session
from kerneloom.rewrites import fuse_layout_corridors

ROOT = Path(__file__).resolve().parent


def build(source, out):
    protocol_path = ROOT / "lowlevel/corridor-protocol.json"
    protocol = json.loads(protocol_path.read_text())
    original = load_bundle(source)
    proposal = next(c for c in original["cases"] if c["family"] == "rewrite")
    reference = next(c for c in original["cases"] if c["arm"] == "fp32")
    planned = json.loads((ROOT / "lowlevel/device-selection.json").read_text())["selected"]
    chosen = next(
        r
        for r in planned
        if r["dataset"] == original["dataset"] and r["model"] == proposal["model_name"]
    )
    if (
        proposal["sha256"] != chosen["candidate_sha256"]
        or original["selection_sha256"] != chosen["search_sha256"]
    ):
        raise ValueError("parent differs from the frozen device selection")
    with output_directory(out) as dest:
        shutil.copytree(source, dest, dirs_exist_ok=True)
        (dest / "manifest.json").unlink()
        rel = f"models/{proposal['model_name']}--rewrite_corridor.onnx"
        path = dest / rel
        transform = fuse_layout_corridors(source / proposal["model"], path)
        arrays = conditions(inputs(source, original, "validation"), protocol["seed"])
        labels = original["data"]["validation"]["labels"]
        binding = proposal["input"]
        classes = proposal["classes"]
        report = {
            "protocol": protocol,
            "protocol_sha256": digest(protocol_path),
            "parent_bundle_sha256": digest(source / "manifest.json"),
            "candidate_sha256": digest(path),
            "transform": transform,
            "test_outputs_accessed_during_validation": False,
            "validation": {},
            "host_timing": {},
        }
        for condition, x in arrays.items():
            values = {}
            for arm, model_path in [
                ("fp32", source / reference["model"]),
                ("proposal", source / proposal["model"]),
                ("corridor", path),
            ]:
                runner = session(model_path)
                values[arm] = logits(runner, binding, x)
                del runner
            np.testing.assert_allclose(
                values["corridor"], values["proposal"], **protocol["equivalence"]
            )
            scores = {a: metrics(labels, v.argmax(1).tolist(), classes) for a, v in values.items()}
            report["validation"][condition] = scores
            if not all(
                quality(scores["corridor"], scores[base], protocol["quality"])
                for base in ["fp32", "proposal"]
            ):
                raise ValueError("corridor variant failed prespecified validation gate")
        case = {
            **proposal,
            "id": proposal["model_name"] + "--rewrite_corridor",
            "arm": "rewrite_corridor",
            "model": rel,
            "sha256": digest(path),
            "size_bytes": path.stat().st_size,
            "graph_transform": transform,
            "validation_search_candidate": "prespecified-corridor-followup",
        }
        original["cases"].append(case)
        original["protocol"]["arms"].append(case["arm"])
        report["candidate_frozen"] = True
        # The candidate is accepted using validation only. Timing cannot replace it.
        rng = random.Random(protocol["seed"])
        timing = protocol["host_timing"]
        x = arrays["clean"][0]
        for _ in range(timing["rounds"]):
            order = list(original["cases"])
            rng.shuffle(order)
            for item in order:
                runner = session(dest / item["model"])
                feed = {binding: x}
                result = timed(
                    lambda r=runner, f=feed: r.run(None, f), timing["warmup"], timing["repeats"]
                )
                report["host_timing"].setdefault(item["id"], []).append(result)
                del runner
        write(dest / "corridor-validation.json", report)
        original["corridor_validation_sha256"] = digest(dest / "corridor-validation.json")
        original["parent_bundle_sha256"] = report["parent_bundle_sha256"]
        runner = session(path)
        for split in ["validation", "test"]:
            data = inputs(source, original, split)
            values = logits(runner, binding, data)
            expected = f"data/{case['id']}-{split}.f32"
            values.astype("<f4").tofile(dest / expected)
            case[split + "_expected"] = expected
        del runner
        write(dest / "protocol.json", original["protocol"])
        original["protocol_sha256"] = digest(dest / "protocol.json")
        original["files"] = {
            str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()
        }
        write(dest / "manifest.json", original)
    return original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    b = build(a.source, a.out)
    print(json.dumps({"cases": len(b["cases"]), "dataset": b["dataset"]}))
