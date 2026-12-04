"""Plot full cloud evidence. Optional plotting dependency: matplotlib."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "fp32": "Direct FP32",
    "direct_dynamic_int8": "Direct dynamic INT8",
    "direct_static_qdq": "Direct static QDQ",
    "weighted_fp32": "Weighted low-rank FP32",
    "weighted_dynamic_int8": "Weighted low-rank + INT8",
    "weighted_static_qdq": "Weighted low-rank + QDQ",
    "temporal_candidate": "Temporal compute reduction",
}
PANELS = {
    "original-har7": "UCI HAR · CNN seed 7 · low-rank panel",
    "temporal-har19": "UCI HAR · CNN seed 19 · temporal panel",
    "temporal-dsads7": "DSADS · CNN seed 7 · temporal panel",
    "temporal-dsads19": "DSADS · CNN seed 19 · temporal panel",
}


def plot(root, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    figure, axes = plt.subplots(4, 2, figsize=(13, 15), gridspec_kw={"width_ratios": [1.2, 1]})
    figure.set_facecolor("#faf9f6")
    for (name, title), (latency, accuracy) in zip(PANELS.items(), axes, strict=True):
        result = json.loads((root / name / "summary.json").read_text())
        if not result["complete"]:
            raise ValueError("plot requires complete panels")
        rows = [r for r in result["rows"] if r["status"] == "ok"]
        baseline = next(r for r in rows if r["arm"] == "fp32")
        colors = [
            "#a4543d" if r["arm"].startswith(("weighted", "temporal")) else "#536b77" for r in rows
        ]
        pos = np.arange(len(rows))
        medians = np.array([r["vendor_trace_median_ms"] for r in rows]) * 1000
        latency.barh(pos, medians, color=colors, alpha=0.75, height=0.55)
        for y, r, median in zip(pos, rows, medians, strict=True):
            points = np.array(r["vendor_trace_round_median_ms"]) * 1000
            latency.scatter(points, np.full(len(points), y), c="#182b34", s=16, zorder=3)
            latency.text(
                max(points) + max(medians) * 0.025, y, f"{median:g}", va="center", fontsize=8
            )
        latency.set_yticks(pos, [LABELS.get(r["arm"], r["arm"]) for r in rows])
        latency.invert_yaxis()
        latency.set_xlim(0, max(max(r["vendor_trace_round_median_ms"]) * 1000 for r in rows) * 1.2)
        latency.set_xlabel("Inference µs · bar: median of job medians · dots: five jobs")
        latency.set_title(title, loc="left", pad=13, fontweight="bold")
        delta = np.array([r["test"]["accuracy"] - baseline["test"]["accuracy"] for r in rows]) * 100
        accuracy.barh(pos, delta, color=colors, alpha=0.75, height=0.55)
        accuracy.axvline(0, color="#182b34", lw=0.8)
        for y, r, d in zip(pos, rows, delta, strict=True):
            accuracy.annotate(
                f"{r['test']['accuracy'] * 100:.3f}%  ({d:+.3f} pp)",
                (d, y),
                xytext=(5 if d >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if d >= 0 else "right",
                va="center",
                fontsize=8,
            )
        span = max(max(abs(delta)), 0.1)
        accuracy.set_xlim(min(0, min(delta)) - span * 0.8, max(0, max(delta)) + span * 0.8)
        accuracy.set_yticks(pos, [])
        accuracy.invert_yaxis()
        accuracy.set_xlabel("Full test accuracy change vs direct FP32 · percentage points")
        accuracy.set_title("Measured task quality", loc="left", pad=13)
        for ax in (latency, accuracy):
            ax.set_facecolor("#faf9f6")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#b6bebd")
            ax.grid(axis="x", alpha=0.13)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
    figure.suptitle(
        "Kerneloom / Snapdragon 8 Gen 3 CPU evidence",
        x=0.04,
        ha="left",
        fontsize=21,
        fontweight="bold",
        y=0.995,
    )
    figure.text(
        0.04,
        0.014,
        "Samsung Galaxy S24 (Family), Qualcomm Workbench. All trace samples retained. Clay = proposed transform; blue = direct ORT.\nFive service jobs are descriptive repeats, not independent paired trials. No energy, battery, or end-to-end latency claim. Failed builds remain in the raw reports.",
        fontsize=9,
        color="#44555b",
    )
    figure.tight_layout(rect=[0, 0.055, 1, 0.98], h_pad=3, w_pad=3)
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "png"):
        figure.savefig(
            out / f"qualcomm-comparison.{suffix}", dpi=180, facecolor=figure.get_facecolor()
        )
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("experiments/mobile/results/qualcomm-full")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    plot(args.results, args.out)
