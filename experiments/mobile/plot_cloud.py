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


def plot_tradeoff(root, out):
    result = json.loads((root / "original-har7" / "summary.json").read_text())
    if not result["complete"]:
        raise ValueError("plot requires a complete panel")
    rows = [r for r in result["rows"] if r["status"] == "ok"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10, 5.8))
    fig.set_facecolor("#faf9f6")
    ax.set_facecolor("#faf9f6")
    offsets = {
        "fp32": (6, 8),
        "direct_dynamic_int8": (7, 7),
        "direct_static_qdq": (7, 8),
        "weighted_fp32": (-5, 19),
        "weighted_dynamic_int8": (7, -18),
        "weighted_static_qdq": (7, 8),
    }
    for row in rows:
        proposed = row["arm"].startswith("weighted")
        color = "#a4543d" if proposed else "#536b77"
        values = np.asarray(row["vendor_trace_round_median_ms"]) * 1000
        x, y = row["vendor_trace_median_ms"] * 1000, row["test"]["accuracy"] * 100
        ax.plot([min(values), max(values)], [y, y], color=color, alpha=0.25, linewidth=2)
        ax.scatter([x], [y], color=color, s=80 if row["arm"] == "weighted_fp32" else 45, zorder=3)
        ax.annotate(
            LABELS[row["arm"]] + f"\n{x:g} µs · {y:.3f}%",
            (x, y),
            xytext=offsets[row["arm"]],
            textcoords="offset points",
            fontsize=9,
            color=color,
        )
    front = [
        r
        for r in rows
        if not any(
            o["vendor_trace_median_ms"] <= r["vendor_trace_median_ms"]
            and o["test"]["accuracy"] >= r["test"]["accuracy"]
            and (
                o["vendor_trace_median_ms"] < r["vendor_trace_median_ms"]
                or o["test"]["accuracy"] > r["test"]["accuracy"]
            )
            for o in rows
        )
    ]
    front.sort(key=lambda r: r["vendor_trace_median_ms"])
    ax.plot(
        [r["vendor_trace_median_ms"] * 1000 for r in front],
        [r["test"]["accuracy"] * 100 for r in front],
        color="#9c9d91",
        linestyle=":",
        linewidth=1,
        zorder=1,
    )
    ax.set(
        xlabel="Inference latency (µs) · lower is better",
        ylabel="Full test accuracy (%) · higher is better",
        xlim=(25, 108),
        ylim=(91.25, 91.82),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.12)
    fig.suptitle(
        "An additional measured trade-off",
        x=0.08,
        ha="left",
        fontsize=20,
        fontweight="bold",
        y=0.99,
    )
    ax.set_title(
        "UCI HAR · CNN seed 7 · Samsung Galaxy S24 (Family) CPU", loc="left", fontsize=11, pad=15
    )
    fig.text(
        0.08,
        0.02,
        "Dots: median of five raw-trace job medians. Lines: observed min–max, not confidence intervals.\nDotted frontier uses aggregate measurements only. Overlapping ranges do not establish statistical superiority.",
        fontsize=9,
        color="#44555b",
    )
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "png"):
        fig.savefig(out / f"qualcomm-har-tradeoff.{suffix}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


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
    parser.add_argument("--tradeoff-only", action="store_true")
    args = parser.parse_args()
    plot_tradeoff(args.results, args.out)
    if not args.tradeoff_only:
        plot(args.results, args.out)
