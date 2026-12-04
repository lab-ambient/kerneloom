"""Package frozen validation-selected candidates and explicit ORT controls."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import digest, environment, write

from kerneloom.contracts import Dataset, disjoint, inspect_model, output_directory, session

ROOT = Path(__file__).resolve().parent


def build(source, search, name, out, *, family="temporal"):
    if family not in ("temporal", "rewrite"):
        raise ValueError("unsupported candidate family")
    selection_key = "selected_temporal" if family == "temporal" else "selected_rewrite"
    candidate_arm = family + "_candidate"
    prefix = "factor-1" if family == "temporal" else "direct"
    search_file = search / "validation-search.json"
    results = json.loads(search_file.read_text())
    if not results.get("selection_frozen") or results["test_outputs_accessed"]:
        raise ValueError("requires frozen validation-only selection")
    model = next(m for m in results["models"] if m["name"] == name)
    selected = model.get(selection_key)
    if selected is None:
        raise ValueError("no frozen candidate passed the declared validation gates")
    candidates = {r["id"]: r for r in model["candidates"]}
    arms = {
        "fp32": f"{prefix}-fp32",
        "direct_dynamic_int8": f"{prefix}-dynamic_int8",
        "direct_static_qdq": f"{prefix}-qdq_u8s8_conv",
        candidate_arm: selected,
    }
    if model["selected_direct"] not in arms.values():
        arms["direct_tuned"] = model["selected_direct"]
    chosen = candidates[selected]
    if not chosen.get("quality_vs_fp32") or not chosen.get("quality_vs_selected_direct"):
        raise ValueError("frozen candidate does not pass validation gates")
    reference = source / name / "reference.onnx"
    if digest(reference) != model["reference_sha256"]:
        raise ValueError("checkpoint differs from validation search")
    spec = inspect_model(reference)
    binding = next(iter(spec["inputs"]))
    splits = {
        s: Dataset(source / f"{s}.json", spec["inputs"])
        for s in ("calibration", "validation", "test")
    }
    for a, b in [("calibration", "validation"), ("calibration", "test"), ("validation", "test")]:
        disjoint(splits[a], splits[b])
    if [s["id"] for s in splits["validation"].samples] != model["validation_ids"]:
        raise ValueError("validation split identity changed")
    protocol = json.loads((ROOT / "protocol.json").read_text())
    protocol.update(
        purpose=f"Frozen {family} candidate versus matched direct ORT controls",
        models=[name],
        arms=list(arms),
        quality=results["protocol"]["quality"],
        selection="Device validation quality then latency; test never reselects. Host stress screening is separate from native clean-input quality. Direct QDQ is retained even if it failed host stress screening.",
    )
    with output_directory(out) as dest:
        write(dest / "protocol.json", protocol)
        shutil.copyfile(search_file, dest / "validation-search.json")
        obj = {
            "version": 1,
            "dataset": results["dataset"],
            "protocol": protocol,
            "protocol_sha256": digest(dest / "protocol.json"),
            "shape": spec["inputs"][binding]["shape"],
            "build_environment": {"ort": ort.__version__, **environment()},
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "smoke_only": False,
            "data": {},
            "cases": [],
            "files": {},
            "calibration_ids": model["calibration_ids"],
            "selection_sha256": digest(search_file),
            "attribution": "UCI HAR DOI 10.24432/C54S4K / DSADS DOI 10.24432/C5C59F, CC BY 4.0. Original weights Apache-2.0. Public cohorts previously used; exploratory study.",
        }
        (dest / "data").mkdir()
        (dest / "models").mkdir()
        for split in ("validation", "test"):
            data = splits[split]
            labels = json.loads((source / f"{split}-labels.json").read_text())["labels"]
            rel = f"data/{split}.f32"
            data.arrays[binding].astype("<f4").tofile(dest / rel)
            obj["data"][split] = {
                "file": rel,
                "count": len(data.samples),
                "labels": [labels[s["id"]][0] for s in data.samples],
                "sample_ids": [s["id"] for s in data.samples],
            }
        for arm, candidate_id in arms.items():
            selected_row = candidates[candidate_id]
            source_model = search / selected_row["model"]
            if digest(source_model) != selected_row["sha256"] or selected_row["status"] != "ok":
                raise ValueError("selected graph hash/status mismatch")
            ident = f"{name}--{arm}"
            rel = f"models/{ident}.onnx"
            shutil.copyfile(source_model, dest / rel)
            info = inspect_model(dest / rel)
            classes = next(iter(info["outputs"].values()))["shape"][-1]
            case = {
                "id": ident,
                "model_name": name,
                "arm": arm,
                "family": family if arm == candidate_arm else "direct",
                "status": "ready",
                "model": rel,
                "sha256": digest(dest / rel),
                "reference_sha256": model["reference_sha256"],
                "size_bytes": (dest / rel).stat().st_size,
                "input": binding,
                "output": next(iter(info["outputs"])),
                "shape": obj["shape"],
                "classes": classes,
                "recipe": selected_row["recipe"],
                "temporal_factor": selected_row["factor"],
                "graph_transform": selected_row.get("transform"),
                "validation_search_candidate": candidate_id,
            }
            runner = session(dest / rel)
            for split in ("validation", "test"):
                data = splits[split]
                logits = np.concatenate(
                    [runner.run(None, data.feed(i))[0] for i in range(len(data.samples))]
                )
                if not np.isfinite(logits).all() or logits.shape != (len(data.samples), classes):
                    raise ValueError("invalid expected output")
                expected = f"data/{ident}-{split}.f32"
                logits.astype("<f4").tofile(dest / expected)
                case[f"{split}_expected"] = expected
            obj["cases"].append(case)
        obj["files"] = {str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()}
        write(dest / "manifest.json", obj)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=["temporal", "rewrite"], default="temporal")
    args = parser.parse_args()
    value = build(args.source, args.search, args.model, args.out, family=args.family)
    print(
        json.dumps(
            {
                "dataset": value["dataset"],
                "cases": len(value["cases"]),
                "selection_sha256": value["selection_sha256"],
            }
        )
    )
