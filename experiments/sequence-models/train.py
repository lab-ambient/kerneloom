"""Train fixed small sequence models. Never evaluate test outputs in this script."""

import argparse
import io
import json
import math
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from kerneloom.contracts import (
    Dataset,
    disjoint,
    inspect_model,
    read_json,
    session,
    sha256,
    write_json,
)

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    "uci-har": (
        "https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    ),
    "dsads": (
        "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip",
        "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e",
    ),
}


def archive(name, cache):
    path = cache / f"{name}-cache" / f"{name}.zip"
    url, expected = ARCHIVES[name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read(200 * 1024**2))
    if sha256(path) != expected:
        raise ValueError(f"unexpected {name} archive hash")
    return path


def raw_data(name, cache):
    path = archive(name, cache)
    if name == "uci-har":
        with (
            zipfile.ZipFile(path) as outer,
            zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
        ):
            rows = {}
            for split in ("train", "test"):
                prefix = f"UCI HAR Dataset/{split}/"
                channels = [
                    f"{sensor}_{axis}"
                    for sensor in ("body_acc", "body_gyro", "total_acc")
                    for axis in "xyz"
                ]
                x = np.stack(
                    [
                        np.loadtxt(
                            io.BytesIO(z.read(prefix + f"Inertial Signals/{c}_{split}.txt")),
                            dtype="f4",
                        )
                        for c in channels
                    ],
                    axis=1,
                )
                y = np.loadtxt(io.BytesIO(z.read(prefix + f"y_{split}.txt")), dtype="int64") - 1
                subjects = np.loadtxt(
                    io.BytesIO(z.read(prefix + f"subject_{split}.txt")), dtype="int64"
                )
                ids = np.asarray([f"har-{split}-{i}" for i in range(len(y))])
                rows[split] = (x, y, subjects, ids)
            return rows
    signals, labels, subjects, ids = [], [], [], []
    with zipfile.ZipFile(path) as z:
        for activity in range(1, 20):
            for subject in range(1, 9):
                for segment in range(1, 61):
                    x = np.loadtxt(
                        io.BytesIO(z.read(f"data/a{activity:02d}/p{subject}/s{segment:02d}.txt")),
                        delimiter=",",
                        dtype="f4",
                    )
                    if x.shape != (125, 45) or not np.isfinite(x).all():
                        raise ValueError("unexpected sensor window")
                    signals.append(x.T)
                    labels.append(activity - 1)
                    subjects.append(subject)
                    ids.append(f"dsads-{subject}-{activity}-{segment}")
    return {"all": (np.stack(signals), np.asarray(labels), np.asarray(subjects), np.asarray(ids))}


class ConvNet(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 48, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(48, 96, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(96, 96, 3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(96, classes)

    def forward(self, x):
        return self.head(self.encoder(x).mean(-1))


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.a = nn.Conv1d(48, 48, 3, padding=dilation, dilation=dilation)
        self.b = nn.Conv1d(48, 48, 3, padding=1)

    def forward(self, x):
        return torch.relu(x + self.b(torch.relu(self.a(x))))


class TCN(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 48, 5, padding=2), nn.ReLU(), Residual(2), Residual(4)
        )
        self.head = nn.Linear(48, classes)

    def forward(self, x):
        return self.head(self.encoder(x).mean(-1))


class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(48), nn.LayerNorm(48)
        self.qkv, self.proj = nn.Linear(48, 144), nn.Linear(48, 48)
        self.ff1, self.ff2 = nn.Linear(48, 96), nn.Linear(96, 48)

    def forward(self, x):
        b, t, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, 3, 16).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attention = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(16), dim=-1)
        y = (attention @ v).transpose(1, 2).reshape(b, t, 48)
        x = x + self.proj(y)
        return x + self.ff2(torch.relu(self.ff1(self.norm2(x))))


class SensorAttention(nn.Module):
    def __init__(self, channels, classes, length):
        super().__init__()
        self.patch = nn.Conv1d(channels, 48, 5, stride=4, padding=2)
        self.position = nn.Parameter(torch.zeros(1, (length + 3) // 4, 48))
        self.blocks = nn.Sequential(AttentionBlock(), AttentionBlock())
        self.head = nn.Linear(48, classes)

    def forward(self, x):
        return self.head(self.blocks(self.patch(x).transpose(1, 2) + self.position).mean(1))


def save_split(root, split, row):
    x, y, subjects, ids = row
    np.savez_compressed(root / f"{split}.npz", signal=x[:, None].astype("f4"))
    write_json(
        root / f"{split}.json",
        {
            "version": 1,
            "arrays": f"{split}.npz",
            "samples": [
                {"id": str(i), "group": f"subject-{s}", "condition": "recorded"}
                for i, s in zip(ids, subjects, strict=True)
            ],
        },
    )
    write_json(
        root / f"{split}-labels.json",
        {"version": 1, "labels": {str(i): [int(label)] for i, label in zip(ids, y, strict=True)}},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("artifacts"))
    parser.add_argument("--dataset", choices=("uci-har", "dsads"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = read_json(ROOT / "protocol.json")
    torch.set_num_threads(protocol["training_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = raw_data(args.dataset, args.cache)
    if args.dataset == "uci-har":
        x, y, subjects, ids = data["train"]
        masks = {
            "calibration": np.isin(subjects, [25, 26, 27]),
            "validation": np.isin(subjects, [28, 29, 30]),
        }
        masks["training"] = ~(masks["calibration"] | masks["validation"])
    else:
        x, y, subjects, ids = data["all"]
        masks = {
            "training": subjects <= 4,
            "calibration": subjects == 5,
            "validation": subjects == 6,
            "test": subjects >= 7,
        }
    mean = x[masks["training"]].mean(axis=(0, 2), keepdims=True)
    scale = x[masks["training"]].std(axis=(0, 2), keepdims=True).clip(1e-6)
    x = ((x - mean) / scale).astype("f4")
    np.savez(args.out / "normalization.npz", mean=mean, scale=scale)
    for split, mask in masks.items():
        save_split(args.out, split, (x[mask], y[mask], subjects[mask], ids[mask]))
    if args.dataset == "uci-har":
        tx, ty, ts, ti = data["test"]
        save_split(args.out, "test", (((tx - mean) / scale).astype("f4"), ty, ts, ti))
    channels, length, classes = x.shape[1], x.shape[2], int(y.max() + 1)
    specs = {"signal": {"dtype": "float32", "shape": [1, channels, length]}}
    splits = {
        s: Dataset(args.out / f"{s}.json", specs)
        for s in ("training", "calibration", "validation", "test")
    }
    for i, a in enumerate(splits.values()):
        for b in list(splits.values())[i + 1 :]:
            disjoint(a, b)
    train_x, train_y = (
        torch.from_numpy(x[masks["training"]]),
        torch.from_numpy(y[masks["training"]]),
    )
    summary = {
        "dataset": args.dataset,
        "protocol_sha256": sha256(ROOT / "protocol.json"),
        "normalization_sha256": sha256(args.out / "normalization.npz"),
        "data": {k: v.provenance for k, v in splits.items()},
        "environment": {"platform": platform.platform(), "torch": torch.__version__},
        "models": [],
    }
    for architecture in protocol["architectures"]:
        for seed in protocol["seeds"]:
            name = f"{architecture}-seed-{seed}"
            dest = args.out / name
            dest.mkdir()
            torch.manual_seed(seed)
            model = {
                "cnn": lambda: ConvNet(channels, classes),
                "tcn": lambda: TCN(channels, classes),
                "attention": lambda: SensorAttention(channels, classes, length),
            }[architecture]()
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=protocol["learning_rate"],
                weight_decay=protocol["weight_decay"],
            )
            start, losses = time.perf_counter(), []
            for epoch in range(protocol["epochs"]):
                model.train()
                order = torch.randperm(len(train_y))
                total = 0
                for batch in order.split(protocol["batch_size"]):
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(train_x[batch]), train_y[batch])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5)
                    opt.step()
                    total += float(loss.detach()) * len(batch)
                losses.append(total / len(train_y))
                print(args.dataset, name, epoch + 1, round(losses[-1], 4), flush=True)
            training_seconds = time.perf_counter() - start
            model.eval()
            torch.save(model.state_dict(), dest / "weights.pt")
            example = train_x[:1]
            graph = dest / "reference.onnx"
            torch.onnx.export(
                model,
                (example,),
                str(graph),
                input_names=["signal"],
                output_names=["logits"],
                opset_version=18,
                dynamo=False,
                external_data=False,
            )
            onnx.checker.check_model(onnx.load(graph))
            inspect_model(graph)
            sess = session(graph)
            errors = []
            with torch.no_grad():
                for i in range(8):
                    expected = model(train_x[i : i + 1]).numpy()
                    actual = sess.run(None, {"signal": train_x[i : i + 1].numpy()})[0]
                    errors.append(float(np.max(np.abs(expected - actual))))
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
            summary["models"].append(
                {
                    "name": name,
                    "architecture": architecture,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "training_seconds": training_seconds,
                    "losses": losses,
                    "sha256": sha256(graph),
                    "export_max_abs_error": max(errors),
                }
            )
            write_json(args.out / "training-summary.json", summary)
    print(json.dumps({"complete": str(args.out), "models": len(summary["models"])}))


if __name__ == "__main__":
    main()
