"""Pinned public sensor archives and deterministic dataset serialization."""

import io
import urllib.request
import zipfile

import numpy as np

from kerneloom.contracts import sha256, write_json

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
