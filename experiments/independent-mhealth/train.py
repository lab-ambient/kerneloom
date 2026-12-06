"""Prepare a new subject-disjoint benchmark; never inspect test predictions here."""

import hashlib
import io
import json
import platform
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "sequence-models"))
from data import save_split
from train import TCN, ConvNet

from kerneloom.contracts import session, sha256

p = json.loads((HERE / "protocol.json").read_text())
work = ROOT / "artifacts/independent-mhealth-v1"
work.mkdir(parents=True, exist_ok=False)
cache = ROOT / "artifacts/mhealth.zip"
if not cache.exists():
    urllib.request.urlretrieve(p["dataset"]["url"], cache)
summary = {
    "protocol_sha256": sha256(HERE / "protocol.json"),
    "archive_sha256": sha256(cache),
    "platform": platform.platform(),
    "models": [],
    "sources": [],
}
xs, ys, subjects, ids = [], [], [], []
with zipfile.ZipFile(cache) as z:
    for subject in range(1, 11):
        name = next(n for n in z.namelist() if n.endswith(f"/mHealth_subject{subject}.log"))
        raw = z.read(name)
        summary["sources"].append({"subject": subject, "sha256": hashlib.sha256(raw).hexdigest()})
        a = np.loadtxt(io.BytesIO(raw), dtype=np.float32)
        assert a.shape[1] == 24 and np.isfinite(a).all()
        for start in range(0, len(a) - 127, 128):
            window = a[start : start + 128]
            label = int(window[0, -1])
            if 1 <= label <= 12 and np.all(window[:, -1] == label):
                xs.append(window[:, :23].T)
                ys.append(label - 1)
                subjects.append(subject)
                ids.append(f"mhealth-{subject}-{start}")
x = np.asarray(xs, dtype="f4")
y = np.asarray(ys, dtype="i8")
subjects = np.asarray(subjects)
ids = np.asarray(ids)
masks = {k: np.isin(subjects, v) for k, v in p["dataset"]["subjects"].items()}
mean = x[masks["training"]].mean((0, 2), keepdims=True)
scale = x[masks["training"]].std((0, 2), keepdims=True).clip(1e-6)
x = (x - mean) / scale
np.savez(work / "normalization.npz", mean=mean, scale=scale)
summary["splits"] = {}
for split, mask in masks.items():
    save_split(work, split, (x[mask], y[mask], subjects[mask], ids[mask]))
    summary["splits"][split] = {
        "windows": int(mask.sum()),
        "labels": np.bincount(y[mask], minlength=12).tolist(),
        "array_sha256": sha256(work / f"{split}.npz"),
    }
training = p["training"]
torch.set_num_threads(training["threads"])
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
tx = torch.from_numpy(x[masks["training"]])
ty = torch.from_numpy(y[masks["training"]])
for arch in training["architectures"]:
    for seed in training["seeds"]:
        torch.manual_seed(seed)
        model = {"cnn": ConvNet, "tcn": TCN}[arch](23, 12)
        opt = torch.optim.AdamW(
            model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
        )
        start = time.perf_counter()
        losses = []
        for epoch in range(training["epochs"]):
            total = 0
            model.train()
            for batch in torch.randperm(len(ty)).split(training["batch_size"]):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(tx[batch]), ty[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
                total += float(loss.detach()) * len(batch)
            losses.append(total / len(ty))
            print(arch, seed, epoch + 1, losses[-1], flush=True)
        dest = work / f"{arch}-seed-{seed}"
        dest.mkdir()
        model.eval()
        graph = dest / "reference.onnx"
        torch.onnx.export(
            model,
            (tx[:1],),
            str(graph),
            input_names=["signal"],
            output_names=["logits"],
            opset_version=18,
            dynamo=False,
            external_data=False,
        )
        s = session(graph)
        with torch.no_grad():
            for i in range(8):
                np.testing.assert_allclose(
                    s.run(None, {"signal": tx[i : i + 1].numpy()})[0],
                    model(tx[i : i + 1]).numpy(),
                    rtol=1e-4,
                    atol=1e-4,
                )
        summary["models"].append(
            {
                "architecture": arch,
                "seed": seed,
                "model_sha256": sha256(graph),
                "training_seconds": time.perf_counter() - start,
                "losses": losses,
            }
        )
        (work / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
(HERE / "training-results.json").write_text(json.dumps(summary, indent=2) + "\n")
