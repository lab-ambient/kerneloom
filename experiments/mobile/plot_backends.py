"""Render all matched CPU controls and complete NPU panels from public evidence.

Run with an isolated plotting environment: uv run --no-project --with
matplotlib==3.10.8 python experiments/mobile/plot_backends.py --kind cpu
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PANELS = [("har19", "UCI HAR CNN · seed 19"), ("dsads-tcn7", "DSADS TCN · seed 7")]
COLORS = {"paper": "#f8f8f5", "ink": "#26343d", "slate": "#60798a", "red": "#a3483d"}


def read(path):
    return json.loads(path.read_text())


def render(kind):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7))
    fig.patch.set_facecolor(COLORS["paper"])
    for ax, (panel, title) in zip(axes, PANELS, strict=True):
        ax.set_facecolor(COLORS["paper"])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, pad=16)
        if kind.startswith("cpu"):
            folder = "backend-host-repeat" if kind == "cpu-repeat" else "backend-host"
            summary = read(ROOT / "experiments/mobile/results" / folder / panel / "summary.json")
            records = summary["records"]
            if kind == "cpu-repeat":
                ax.set_title(
                    title + "\n" + summary["protocol"]["environment"]["model name"],
                    loc="left",
                    fontsize=10,
                    pad=16,
                )
            labels = []
            for i, row in enumerate(records):
                c = row["comparison"]
                delta = 100 * c["latency_reduction"]
                passed = c["observed_accuracy_preserving_speedup"]
                control = {
                    "fp32": "FP32",
                    "direct_dynamic_int8": "Dynamic INT8",
                    "direct_static_qdq": "Static QDQ",
                }[row["direct_control"]]
                labels.append(f"{control} / {row['mode']}")
                ax.barh(i, delta, color=COLORS["red"] if passed else COLORS["slate"], height=0.62)
                verdict = (
                    "PASS"
                    if passed
                    else "quality fails"
                    if not c["observed_zero_task_loss"]
                    else "timing fails"
                )
                ax.text(43, i, f"{delta:+.2f}% · {verdict}", va="center", fontsize=9)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xlim(-80 if kind == "cpu-repeat" else -45, 91)
            ax.set_xticks(
                [-80, -60, -40, -20, 0, 20, 40] if kind == "cpu-repeat" else [-40, -20, 0, 20, 40]
            )
            ax.axvline(0, color=COLORS["ink"], linewidth=0.8)
            ax.set_xlabel("Latency reduction vs matched direct control (%)")
        else:
            folder = ROOT / "experiments/mobile/results/lowlevel-npu" / panel
            summary = read(folder / "summary.json")
            if not summary["complete"]:
                raise ValueError("cannot plot incomplete hardware evidence")
            quality = {r["id"]: r for r in read(folder / "accelerator-audit.json")["rows"]}
            rows = summary["rows"]
            io_folder = ROOT / "experiments/mobile/results/qnn-io" / panel
            followup = read(io_folder / "summary.json")
            if not followup["complete"]:
                raise ValueError("cannot plot incomplete QNN follow-up")
            io_quality = read(io_folder / "accelerator-audit.json")["rows"][0]
            rows = [*rows, followup["rows"][0]]
            labels = []
            scale = max(max(r["vendor_trace_round_median_ms"]) * 1000 for r in rows)
            for i, row in enumerate(rows):
                is_followup = i == len(rows) - 1
                q = io_quality if is_followup else quality[row["id"]]
                name = {
                    "fp32": "Source FP32",
                    "direct_dynamic_int8": "Dynamic INT8",
                    "direct_static_qdq": "Static QDQ",
                    "rewrite_candidate": "Initial rewrite",
                    "rewrite_corridor": "Corridor rewrite",
                }[row["arm"]]
                if is_followup:
                    name = "QDQ / QNN I/O follow-up"
                labels.append(name)
                values = np.asarray(row["vendor_trace_round_median_ms"]) * 1000
                if values.shape != (5,) or row["status"] != "ok":
                    raise ValueError("plot requires five completed profile jobs")
                median = np.median(values)
                ax.barh(
                    i,
                    median,
                    height=0.62,
                    color=COLORS["slate"]
                    if is_followup or row["arm"].startswith("rewrite")
                    else "#bdc5ca",
                )
                ax.plot(values, np.full(5, i), "|", markersize=9, color=COLORS["ink"])
                quality_pass = all(q["original_cpu_fp32_quality_pass"].values())
                placement = "NPU" if q["npu_only_every_profile"] else "mixed"
                ax.text(
                    scale * 1.04,
                    i,
                    f"{median:.1f} µs · {'Q+' if quality_pass else 'Q−'} · {placement}",
                    va="center",
                    fontsize=9,
                )
            ax.set_yticks(range(len(rows)), labels)
            ax.set_xlim(0, scale * 1.8)
            ax.set_xlabel("Vendor trace latency (µs) · lower is better")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    title = (
        "Every direct control. Every quality gate."
        if kind.startswith("cpu")
        else "NPU execution is not automatically a faster deployment."
    )
    subtitle = (
        "Matched Linux x86 CPU · ORT 1.32.0 · frozen corridor candidates · all 12 comparisons"
        if kind.startswith("cpu")
        else "Galaxy S24 family · all five frozen arms + the separate single-option QNN I/O follow-up"
    )
    if kind == "cpu-repeat":
        title = "A measured gain is hardware-specific."
        subtitle = "Independent CPU repeat · ORT 1.32.0 · same frozen models · all 12 comparisons"
    fig.suptitle(title + "\n" + subtitle, x=0.025, ha="left", fontsize=14, y=0.98)
    footer = (
        "Positive: lower latency. Negative: higher latency. PASS requires zero observed task loss in both splits and >5% separation of all round medians.\n"
        "Static QDQ remains faster. Host and bound paths have different timing boundaries. Exact CPU model was not recorded; no GPU claim."
        if kind.startswith("cpu")
        else "Bars: median of five job medians. Marks: every job. Q+: original CPU FP32 quality policy passes on both splits; Q−: at least one fails.\n"
        "NPU/mixed: reported operator placement. Vendor defaults can use FP16. Follow-up jobs are not paired trials. No energy or end-to-end claim."
    )
    if kind == "cpu-repeat":
        footer = footer.replace(
            "Exact CPU model was not recorded; no GPU claim.",
            "CPU identity is recorded per panel; no GPU claim.",
        )
    fig.text(0.025, 0.035, footer, fontsize=9, color=COLORS["ink"])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.77, bottom=0.23, wspace=0.65)
    target = ROOT / "assets" / f"backend-{kind}"
    for suffix in ("png", "svg"):
        fig.savefig(
            target.with_suffix("." + suffix),
            dpi=150,
            facecolor=fig.get_facecolor(),
            metadata={"Creator": "Kerneloom public evidence"},
        )
        if suffix == "svg":
            path = target.with_suffix(".svg")
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("cpu", "cpu-repeat", "npu"), required=True)
    render(parser.parse_args().kind)
