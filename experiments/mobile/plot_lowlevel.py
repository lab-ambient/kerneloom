"""Render all frozen layout panels from public summaries; no best-platform selection."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["fp32", "direct_dynamic_int8", "direct_static_qdq", "rewrite_candidate", "rewrite_corridor"]
LABELS = [
    "ORT FP32",
    "ORT dynamic INT8",
    "ORT static QDQ",
    "Layout only / equalized",
    "Layout + corridor",
]


def render(kind):
    if kind in ("native", "native-ort132"):
        groups = [
            ("ubuntu-latest", "Linux x86"),
            ("ubuntu-24.04-arm", "Linux ARM64"),
            ("macos-latest", "macOS ARM64"),
        ]
        panels = [
            ("uci-har-cnn-seed-19", "UCI HAR CNN · seed 19"),
            ("dsads-tcn-seed-7", "DSADS TCN · seed 7"),
        ]
        paths = [
            (ROOT / f"experiments/mobile/results/lowlevel-{kind}/{os}-{panel}", title, model)
            for os, title in groups
            for panel, model in panels
        ]
        timekey = "round_p50_ms"
        subtitle = (
            "Independent native CPU confirmation · ORT "
            + ("1.32.0" if kind.endswith("ort132") else "1.23.2")
            + " · one thread · all five frozen arms"
        )
    else:
        paths = [
            (
                ROOT / f"experiments/mobile/results/lowlevel-cloud/{key}",
                "Snapdragon 8 Gen 3 · CPU",
                title,
            )
            for key, title in [
                ("har19", "UCI HAR CNN · seed 19"),
                ("dsads-tcn7", "DSADS TCN · seed 7"),
            ]
        ]
        timekey = "vendor_trace_round_median_ms"
        subtitle = (
            "Samsung Galaxy S24 family · Android 14 · Qualcomm cloud CPU · all five frozen arms"
        )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(
        len(paths) // 2,
        2,
        figsize=(14, 5.6 if kind == "cloud" else 3.0 * (len(paths) // 2) + 1.3),
        squeeze=False
    )
    fig.patch.set_facecolor("#f8f8f5")
    for ax, (folder, platform, model) in zip(axs.flat, paths):
        result = json.loads((folder / "summary.json").read_text())
        if not result["complete"]:
            raise ValueError("Only complete panels can be plotted")
        index = json.loads((folder / "index.json").read_text())
        rows = {r["arm"]: r for r in result["rows"]}
        baseline = rows["fp32"]
        audit = json.loads((folder / "audit.json").read_text())["comparisons"]
        winner = any(
            r["candidate"].endswith("--rewrite_corridor")
            and r["direct"].endswith("--fp32")
            and r["observed_accuracy_preserving_speedup"]
            for r in audit
        )
        ax.set_facecolor("#f8f8f5")
        scale = max(max(rows[a][timekey]) * 1000 for a in ARMS)
        for i, arm in enumerate(ARMS):
            row = rows[arm]
            values = np.asarray(row[timekey]) * 1000
            value = np.median(values)
            color = (
                "#a3483d"
                if arm == "rewrite_corridor" and winner
                else "#60798a"
                if arm.startswith("rewrite")
                else "#bdc5ca"
            )
            ax.barh(i, value, height=0.53, color=color, zorder=2)
            ax.plot(
                values,
                np.full(len(values), i),
                "|",
                color="#1d2c35",
                markersize=9,
                alpha=0.8,
                zorder=3,
            )
            ax.text(scale * 1.03, i, f"{value:.2f} µs", ha="left", va="center", fontsize=9)
        reduction = 100 * (
            1 - np.median(rows["rewrite_corridor"][timekey]) / np.median(baseline[timekey])
        )
        verdict = f"Corridor vs FP32: {abs(reduction):.2f}% {'lower' if reduction >= 0 else 'higher'} latency"
        if kind != "cloud" and platform == "Linux x86":
            platform += " · " + index["environment"]["model name"].split(" Processor")[0].replace(
                " 96-Core", ""
            ).replace(" 64-Core", "").replace(" 80-Core", "")
        ax.set_title(model + "\n" + platform, loc="left", fontsize=10, pad=12)
        ax.set_yticks(range(5), LABELS)
        ax.invert_yaxis()
        ax.set_xlim(0, scale * 1.32)
        ax.set_xlabel("Resident forward latency (µs) · lower is better", fontsize=9)
        ax.grid(axis="x", alpha=0.18, zorder=0)
        ax.text(
            0,
            -0.29,
            verdict,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            color="#a3483d" if winner else "#43596b",
        )
    fig.suptitle(
        "Equivalent math. Hardware-dependent speed.\n" + subtitle,
        x=0.025,
        ha="left",
        fontsize=14,
        y=0.985,
    )
    fig.text(
        0.025,
        0.025,
        "Bars: median of five round/job medians. Marks: every round/job. Red: corridor passes zero observed quality loss + >5% range separation vs FP32.\n"
        + (
            "Consult full quality/audit tables. Cloud job ranges overlap; no energy/RAM or end-to-end inference claim."
            if kind == "cloud"
            else "Static QDQ is faster but loses test quality. See full quality tables; timing excludes acquisition, preprocessing and loading. No energy/RAM claim."
        ),
        fontsize=9,
        color="#43596b",
    )
    fig.subplots_adjust(
        left=0.15,
        right=0.96,
        top=0.76 if kind == "cloud" else 0.89,
        bottom=0.29 if kind == "cloud" else 0.14,
        hspace=0.8,
        wspace=0.64,
    )
    dest = ROOT / "assets" / f"lowlevel-{kind}"
    for suffix in ("svg", "png", "pdf"):
        fig.savefig(
            dest.with_suffix("." + suffix),
            dpi=150,
            facecolor=fig.get_facecolor(),
            metadata={"Creator": "Kerneloom public evidence"},
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("native", "native-ort132", "cloud"), required=True)
    render(p.parse_args().kind)
