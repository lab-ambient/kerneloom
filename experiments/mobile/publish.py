"""Publish verified host reference records; never promotes them to mobile evidence."""

import argparse
import gzip
import json
import os
from pathlib import Path

from common import digest, load_bundle, write
from report import summarize

ROOT = Path(__file__).resolve().parent


def publish(sources, destination, document, run_url):
    protocol_url = "https://github.com/lab-ambient/kerneloom/blob/"
    first = load_bundle(sources[0][1])
    protocol_url += first["source_commit"] + "/experiments/mobile/protocol.json"
    version = first["protocol"]["version"]
    lines = [
        f"# Mobile experiment harness: Linux reference results (protocol v{version})",
        "",
        "**These are Linux host measurements, not HONOR, Android NPU or Qualcomm cloud results.**",
        "",
        (
            f"[Source GitHub Actions run]({run_url}) · [Protocol]({protocol_url}) · "
            "[Reproduction and APK guide](../experiments/mobile/README.md)"
        ),
        "",
        (
            "Protocol v2 uses matched reduced-range (7-bit range, INT8 storage) weights for all "
            "quantized controls and weighted candidates. Historical protocol-v1 records are retained "
            "[separately](mobile-host-results.md). Native CPU candidates exceeding host numerical "
            "tolerance are conservatively excluded by the reporting safeguard introduced after "
            "cross-platform validation. This is exploratory engineering evidence; zero host "
            "exclusions do not establish Android parity."
            if version == 2
            else "Protocol v1 uses full-range INT8 weights."
        ),
        "",
        (
            "Twelve frozen classifiers × seven fixed recipes = 84 planned cases. "
            "Every candidate failure is retained. Selection uses validation only; test outcomes "
            "cannot change it. The direct control is a fixed three-recipe pool, not the earlier "
            "12-recipe tuned-ORT study. Public test subjects were used in earlier studies."
        ),
        "",
        (
            "The table shows validation-selected deployments. A faster candidate that fails "
            "held-out quality is not a successful deployment. All per-case metrics, confusion "
            "matrices, raw timing samples and bundle manifests are linked below."
        ),
        "",
        "| Dataset / model | Direct recipe | Selected recipe | Direct / selected p50 | Size reduction | Selected test gate | Strict exploratory win |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    destination.mkdir(parents=True, exist_ok=True)
    totals = {"planned": 0, "executed": 0, "failed": 0, "incompatible": 0, "strict_wins": 0}
    links = []
    for dataset, bundle_path, results_path in sources:
        bundle = load_bundle(bundle_path)
        result = json.loads(results_path.read_text())
        if result["kind"] != "host_cpu" or not result["complete"] or result["smoke_only"]:
            raise ValueError("publication requires a complete non-smoke host reference")
        if bundle["protocol"] != first["protocol"]:
            raise ValueError("cannot combine different experimental protocols")
        if bundle["dataset"] != dataset or len(bundle["cases"]) != 42:
            raise ValueError("publication requires all six models and seven recipes")
        summary = summarize(bundle, result, digest(bundle_path / "manifest.json"))
        payload = json.dumps(
            {"manifest": bundle, "result": result},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        raw = destination / f"host-{dataset}.raw.json.gz"
        raw.write_bytes(gzip.compress(payload, mtime=0))
        summary["evidence"] = {
            "run_url": run_url,
            "raw": raw.name,
            "raw_gzip_sha256": digest(raw),
            "source_commit": bundle["source_commit"],
            "environment": bundle["build_environment"],
        }
        write(destination / f"host-{dataset}.json", summary)
        totals["planned"] += len(summary["rows"])
        totals["executed"] += sum(r["status"] == "ok" for r in summary["rows"])
        totals["failed"] += sum(r["status"] == "failed" for r in summary["rows"])
        totals["incompatible"] += sum(r["status"] == "incompatible" for r in summary["rows"])
        for c in summary["comparisons"]:
            totals["strict_wins"] += c.get("strict_exploratory_win", False)
            if c["status"] == "selected_on_validation":
                lines.append(
                    f"| {dataset} / {c['model']} | {c['direct'].split('--')[1]} | "
                    f"{c['kerneloom'].split('--')[1]} | {c['p50_ratio']:.3f}× | "
                    f"{c['size_reduction']:.2%} | {'PASS' if c['kerneloom_test_pass'] else 'FAIL'} | "
                    f"{'YES' if c['strict_exploratory_win'] else 'NO'} |"
                )
            else:
                lines.append(
                    f"| {dataset} / {c['model']} | — | No feasible candidate | — | — | — | NO |"
                )
        links.append(
            f"- {dataset}: [all 42 cases]({os.path.relpath(destination / f'host-{dataset}.json', document.parent)}), "
            f"[lossless raw evidence]({os.path.relpath(raw, document.parent)})."
        )
    lines += [
        "",
        (
            f"**{totals['executed']}/{totals['planned']} cases executed; {totals['failed']} retained failures. "
            f"{totals['incompatible']} numerically incompatible cases excluded. "
            f"{totals['strict_wins']} strict exploratory wins among the 12 selected model comparisons.**"
        ),
        "",
        (
            "Strict exploratory wins require at least 10% smaller ONNX files, greater than 1.05× "
            "speedup in all five validation timing rounds, and passing clean test quality for "
            "both selected candidates. This is not independent held-out timing confirmation. "
            "Linux CPU frequency/scheduling are uncontrolled. No energy, battery, peak-RAM or "
            "physical sensor end-to-end benefit is established."
        ),
        "",
        *links,
        "",
    ]
    document.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--har-bundle", type=Path, required=True)
    parser.add_argument("--har-results", type=Path, required=True)
    parser.add_argument("--dsads-bundle", type=Path, required=True)
    parser.add_argument("--dsads-results", type=Path, required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--destination", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--document", type=Path, default=ROOT.parents[1] / "docs/mobile-host-results.md"
    )
    args = parser.parse_args()
    publish(
        [
            ("uci-har", args.har_bundle, args.har_results),
            ("dsads", args.dsads_bundle, args.dsads_results),
        ],
        args.destination,
        args.document,
        args.run_url,
    )
