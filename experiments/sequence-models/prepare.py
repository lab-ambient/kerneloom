"""Reconstruct model-ready data for frozen checkpoints, without PyTorch or training."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from data import raw_data, save_split

from kerneloom.contracts import Dataset, disjoint, inspect_model, read_json, sha256, write_json

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("uci-har", "dsads"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    frozen = ROOT / "checkpoints" / args.dataset
    manifest = read_json(frozen / "manifest.json")
    if sha256(frozen / "normalization.npz") != manifest["normalization_sha256"]:
        raise ValueError("frozen normalization checksum mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    data = raw_data(args.dataset, args.cache)
    with np.load(frozen / "normalization.npz", allow_pickle=False) as stats:
        mean, scale = stats["mean"], stats["scale"]
    if args.dataset == "uci-har":
        x, y, subjects, ids = data["train"]
        masks = {
            "calibration": np.isin(subjects, [25, 26, 27]),
            "validation": np.isin(subjects, [28, 29, 30]),
        }
        masks["training"] = ~(masks["calibration"] | masks["validation"])
        tx, ty, ts, ti = data["test"]
        save_split(args.out, "test", (((tx - mean) / scale).astype("f4"), ty, ts, ti))
    else:
        x, y, subjects, ids = data["all"]
        masks = {
            "training": subjects <= 4,
            "calibration": subjects == 5,
            "validation": subjects == 6,
            "test": subjects >= 7,
        }
    x = ((x - mean) / scale).astype("f4")
    for split, mask in masks.items():
        save_split(args.out, split, (x[mask], y[mask], subjects[mask], ids[mask]))
    for model in manifest["models"]:
        source = frozen / model["name"] / "reference.onnx"
        if sha256(source) != model["sha256"]:
            raise ValueError("frozen checkpoint checksum mismatch")
        dest = args.out / model["name"]
        dest.mkdir()
        shutil.copyfile(source, dest / "reference.onnx")
    specs = inspect_model(frozen / manifest["models"][0]["name"] / "reference.onnx")["inputs"]
    splits = {
        name: Dataset(args.out / f"{name}.json", specs)
        for name in ("training", "calibration", "validation", "test")
    }
    for i, (name, split) in enumerate(splits.items()):
        fingerprint = hashlib.sha256(
            json.dumps(sorted(split.provenance["input_fingerprints"])).encode()
        ).hexdigest()
        if fingerprint != manifest["input_fingerprints_sha256"][name]:
            raise ValueError(f"{name} reconstructed inputs differ from frozen source")
        for other in list(splits.values())[i + 1 :]:
            disjoint(split, other)
    summary = {
        k: v for k, v in manifest.items() if k not in ("input_fingerprints_sha256", "license")
    }
    summary["data"] = {k: v.provenance for k, v in splits.items()}
    write_json(args.out / "training-summary.json", summary)
    shutil.copyfile(frozen / "normalization.npz", args.out / "normalization.npz")
    print(
        json.dumps(
            {
                "prepared": str(args.out),
                "models": len(manifest["models"]),
                "input_fingerprints": "verified",
                "training": "not required",
            }
        )
    )


if __name__ == "__main__":
    main()
