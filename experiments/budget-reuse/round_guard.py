"""Exploratory replay of every archived fresh run with identical candidate sets."""

import gzip
import json
from pathlib import Path

from kerneloom.engine import Settings, choose
from kerneloom.policy import worst_round_ratio

with gzip.open(Path(__file__).with_name("complete-results.json.gz")) as data:
    runs = json.load(data)["runs"]

for run in runs:
    for i, budget in enumerate(run["budgets"]):
        report = budget["fresh_report"]
        baseline, candidates = report["baseline"], report["candidates"]
        outcome = {"dataset": run["dataset"], "architecture": run["architecture"], "budget": i}
        for name, limit in (("no_cap", None), ("median", None), ("every", 1.0)):
            settings = Settings(
                **{
                    **report["settings"],
                    "max_latency_ratio": None if name == "no_cap" else 1.0,
                    "max_round_latency_ratio": limit,
                }
            )
            settings.validate()
            selected = choose(candidates, baseline, settings)
            outcome[name] = selected
            if selected:
                item = next(c for c in candidates if c["name"] == selected)
                outcome[name + "_worst"] = round(worst_round_ratio(item, baseline, settings), 5)
        print(json.dumps(outcome))
