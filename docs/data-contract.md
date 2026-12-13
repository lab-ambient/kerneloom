# Dataset contract v1

A JSON manifest references one local NPZ archive. Loading disables NumPy pickle support.
No automatic downloads, code callbacks or arbitrary executable adapters.

```json
{
  "version": 1,
  "arrays": "windows.npz",
  "samples": [
    {"id": "window-001", "group": "person-001", "condition": "normal"},
    {"id": "window-002", "group": "person-002", "condition": "missing-gyro"}
  ]
}
```

NPZ keys must match graph input names exactly. For input `signal` shaped `[1,128,6]`,
store an array shaped `[N,1,128,6]`, with exactly the model's dtype. The leading N indexes
model invocations, not the model's batch axis. Bool masks remain bool. Floats must be finite;
represent missing values through the model's explicit mask semantics, not NaN.

`group` must be a stable person/source identifier across all partitions and datasets where
identities overlap. Kerneloom can check supplied identifiers, but cannot detect dishonest or
incorrect provenance, fuzzy duplicates or unknown exposure in a pretrained model.

Calibration versus validation overlap in groups, IDs or identical whole-input records is
rejected. Selection uses validation, never claim it is final held-out testing. `evaluate --run`
checks model identity, reused groups, sample IDs and identical complete input records. Declare all conditions explicitly; they are for
reporting, not used as labels by the calibration sampler.

The current sampler bins total float-input RMS and aggregate bool-input coverage. It does not
understand physical units or know which bool input means availability. Models with unrelated
boolean fields need a future model-specific adapter; do not overstate this heuristic.

Maximum 10,000 invocations and 512 MiB uncompressed NPZ per manifest. Values and exact paths
are not embedded in the optimization report; group and sample identifiers are. Use public or
non-sensitive identifiers. Ambit conformance export intentionally embeds the provided inputs;
only provide examples suitable for redistribution.

## Write a manifest and archive

For a graph whose inputs are `signal: float32[1,128,6]` and `present: bool[1]`, the following
illustrates the file layout. Replace the random fixture with your verified, preprocessed
windows; the snippet is not real sensor data.

```python
import json
from pathlib import Path

import numpy as np

folder = Path("data/example")
folder.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(7)
np.savez_compressed(
    folder / "windows.npz",
    signal=rng.normal(size=(2, 1, 128, 6)).astype(np.float32),
    present=np.ones((2, 1), dtype=bool),
)
manifest = {
    "version": 1,
    "arrays": "windows.npz",
    "samples": [
        {"id": "window-001", "group": "source-001", "condition": "normal"},
        {"id": "window-002", "group": "source-002", "condition": "normal"},
    ],
}
(folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
```

Make separate archives/manifests for calibration, validation and testing. Use the true stable
group identifier for each source; do not manufacture a new group when reusing its windows.
An input mask must express the graph's actual missing-value contract. Kerneloom does not infer
what zero means or synthesize a mask for a model that has none.

## Optional classification labels

Classification evaluation uses a separate strict JSON file. It does not add labels to the
optimization manifest or infer that an embedding is a set of class scores.

```json
{
  "version": 1,
  "labels": {
    "window-001": [0],
    "window-002": [2]
  }
}
```

Keys must exactly match the evaluation manifest's sample IDs, without missing or extra entries.
Each value is a list with one integer class index for each batch row in that invocation.
For score output `[B,C]`, every label must be in `[0,C-1]`; booleans and floating-point labels
are rejected. A batch of two examples requires two labels, such as `[0,2]`.

Declare the output binding explicitly with `--classification-output`. It must contain finite
floating-point scores shaped `[B,C]`, with at least two classes. Class index order must match
your training/export mapping. Kerneloom uses argmax, so either logits or probabilities can
supply scores. It does not train a classification head or turn sensor embeddings into labels.

Classification evaluation bounds the combined reference/candidate confusion matrices across all conditions to 1,048,576 cells. Very large class vocabularies or condition counts are rejected before matrix allocation.

### Batched classification example (`B=2`)

When a model takes a fixed batch of `B=2` examples per invocation (`signal: float32[2,128,6]`, `present: bool[2]`) and outputs `scores: float32[2,3]`, an archive with `N=2` invocations stores `[N,B,...]` (`[2,2,128,6]` for `signal`, `[2,2]` for `present`). Each invocation in `labels.json` carries `B=2` integer class indices in `[0,2]`. Keep `group` tied to a real, stable source per invocation rather than inventing split IDs or mixing unrelated sources into one invocation to bypass overlap checks. The random arrays and labels below are synthetic format examples only, not task-accuracy evidence:

```python
import json
from pathlib import Path

import numpy as np

folder = Path("data/batched_classification_example")
folder.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(11)
np.savez_compressed(
    folder / "windows.npz",
    signal=rng.normal(size=(2, 2, 128, 6)).astype(np.float32),
    present=np.ones((2, 2), dtype=bool),
)
manifest = {
    "version": 1,
    "arrays": "windows.npz",
    "samples": [
        {"id": "batch-001", "group": "source-001", "condition": "normal"},
        {"id": "batch-002", "group": "source-002", "condition": "normal"},
    ],
}
labels = {
    "version": 1,
    "labels": {
        "batch-001": [0, 2],
        "batch-002": [1, 0],
    },
}
(folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
(folder / "labels.json").write_text(json.dumps(labels, indent=2))
```
