"""Explicit, deterministic input stress scenarios in the model's input units.

These are sensitivity tests, not a physical sensor simulator or a robustness proof.
No input, axis, scale, validity binding or label invariance is inferred.
"""

import hashlib
import json
import math

import numpy as np

from .contracts import ContractError, read_json
from .metrics import fidelity, outputs
from .tasks import classification


def validate_suite(suite, specs):
    if (
        not isinstance(suite, dict)
        or set(suite) != {"version", "seed", "scenarios"}
        or type(suite["version"]) is not int
        or suite["version"] != 1
        or type(suite["seed"]) is not int
        or not 0 <= suite["seed"] < 2**32
        or not isinstance(suite["scenarios"], list)
        or not 1 <= len(suite["scenarios"]) <= 12
    ):
        raise ContractError("stress suite requires version 1, uint32 seed and 1..12 scenarios")
    names = set()
    for scenario in suite["scenarios"]:
        if (
            not isinstance(scenario, dict)
            or set(scenario) != {"name", "transforms"}
            or not isinstance(scenario["name"], str)
            or not scenario["name"]
            or len(scenario["name"]) > 128
            or scenario["name"] in names
            or not isinstance(scenario["transforms"], list)
            or not 1 <= len(scenario["transforms"]) <= 16
        ):
            raise ContractError("stress scenarios need unique names and 1..16 transforms")
        names.add(scenario["name"])
        for transform in scenario["transforms"]:
            if not isinstance(transform, dict):
                raise ContractError("stress transform must be an object")
            binding, kind = transform.get("input"), transform.get("kind")
            if not isinstance(binding, str) or binding not in specs:
                raise ContractError("stress transform names an unknown input")
            spec = specs[binding]
            if kind in ("noise", "offset", "gain"):
                if set(transform) != {"input", "kind", "amount"} or spec["dtype"] != "float32":
                    raise ContractError("noise/offset/gain require a float32 input and amount")
                amount = transform["amount"]
                if (
                    isinstance(amount, bool)
                    or not isinstance(amount, (int, float))
                    or not math.isfinite(amount)
                    or abs(amount) > float(np.finfo(np.float32).max)
                    or (kind == "noise" and amount <= 0)
                ):
                    raise ContractError("stress amount must be finite; noise std must be positive")
            elif kind == "dropout":
                if set(transform) != {"input", "kind", "axis", "indices", "fill"}:
                    raise ContractError("dropout requires explicit axis, indices and fill")
                axis, indices, fill = transform["axis"], transform["indices"], transform["fill"]
                if (
                    type(axis) is not int
                    or not 0 <= axis < len(spec["shape"])
                    or not isinstance(indices, list)
                    or not indices
                    or any(type(i) is not int or not 0 <= i < spec["shape"][axis] for i in indices)
                    or len(set(indices)) != len(indices)
                ):
                    raise ContractError("invalid dropout axis or indices (axes include batch)")
                if spec["dtype"] == "bool":
                    if type(fill) is not bool:
                        raise ContractError("boolean dropout requires boolean fill")
                elif spec["dtype"] == "float32":
                    if (
                        isinstance(fill, bool)
                        or not isinstance(fill, (int, float))
                        or not math.isfinite(fill)
                        or abs(fill) > float(np.finfo(np.float32).max)
                    ):
                        raise ContractError("float dropout requires finite float32 fill")
                else:
                    raise ContractError("dropout supports float32 or bool inputs only")
            else:
                raise ContractError("unknown stress transform kind")
    # Detached JSON-safe value: caller mutation cannot change a validated plan.
    return json.loads(json.dumps(suite, allow_nan=False))


def load_suite(path, specs):
    return validate_suite(read_json(path), specs) if path is not None else None


def suite_hash(suite):
    return hashlib.sha256(
        json.dumps(suite, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class StressedDataset:
    """Lazy copy-on-read view; seed is independent of sample order and candidate order."""

    def __init__(self, data, scenario, seed):
        self.data, self.scenario, self.seed = data, scenario, seed
        self.samples = data.samples

    def feed(self, index):
        feed = {name: value.copy() for name, value in self.data.feed(index).items()}
        for order, transform in enumerate(self.scenario["transforms"]):
            name, kind = transform["input"], transform["kind"]
            value = feed[name]
            with np.errstate(over="ignore", invalid="ignore"):
                if kind == "noise":
                    key = json.dumps(
                        [self.seed, self.scenario["name"], self.samples[index]["id"], order]
                    )
                    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "little")
                    rng = np.random.default_rng(seed)
                    value = (
                        value.astype(np.float64)
                        + rng.normal(0, transform["amount"], size=value.shape)
                    ).astype(np.float32)
                elif kind == "offset":
                    value = (value.astype(np.float64) + transform["amount"]).astype(np.float32)
                elif kind == "gain":
                    value = (value.astype(np.float64) * transform["amount"]).astype(np.float32)
                else:
                    selection = [slice(None)] * value.ndim
                    selection[transform["axis"]] = transform["indices"]
                    value[tuple(selection)] = transform["fill"]
            if not np.isfinite(value).all():
                raise ContractError("stress transform produced non-finite input")
            feed[name] = np.ascontiguousarray(value)
        return feed


class StressEvaluator:
    """Cache FP32 scenario outputs; compare each candidate on identical perturbations."""

    def __init__(self, reference_session, data, suite, *, labels=None, output=None):
        self.suite, self.data, self.labels, self.output = suite, data, labels, output
        self.references = {}
        if suite:
            for scenario in suite["scenarios"]:
                view = StressedDataset(data, scenario, suite["seed"])
                self.references[scenario["name"]] = outputs(reference_session, view)

    def evaluate(self, candidate_session):
        if not self.suite:
            return None
        records = []
        for scenario in self.suite["scenarios"]:
            view = StressedDataset(self.data, scenario, self.suite["seed"])
            reference = self.references[scenario["name"]]
            candidate = outputs(candidate_session, view)
            row = {
                "name": scenario["name"],
                "fidelity": fidelity(reference, candidate, view.samples),
            }
            if self.labels is not None:
                row["task"] = classification(
                    reference, candidate, view.samples, self.labels, self.output
                )
            records.append(row)
        return {
            "suite_sha256": suite_hash(self.suite),
            "scenarios": records,
            "scope": "candidate vs FP32 on the same stressed inputs; labels assumed invariant",
        }
