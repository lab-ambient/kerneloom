"""Small CLI, explicit files, no hidden downloads or training."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .architectures import ARCHITECTURES
from .bridge import export_ambit
from .compatibility import model_compatibility
from .contracts import ContractError, inspect_model, read_json
from .demo import create_demo
from .engine import Settings, optimize
from .evaluation import evaluate
from .onboarding import demo_run, doctor


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kerneloom")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check runtime versions and execute a local CPU self-test")
    demo = sub.add_parser("demo", help="create random synthetic fixtures; no trained model")
    demo.add_argument("--out", required=True)
    demo.add_argument("--run", action="store_true", help="also optimize and evaluate held-out data")
    demo.add_argument(
        "--mixed-precision",
        action="store_true",
        help="with --run, use budgeted beam search and explicit synthetic stress tests",
    )
    demo.add_argument("--architecture", choices=ARCHITECTURES, default="mlp")
    inspect = sub.add_parser("inspect", help="check supported ONNX graph contract")
    inspect.add_argument("model")
    compatibility = sub.add_parser(
        "compatibility", help="load a graph and inventory quantization targets"
    )
    compatibility.add_argument("model")
    compatibility.add_argument("--data", help="optionally execute an input manifest")
    backend = sub.add_parser(
        "benchmark-backends", help="confirm frozen graphs on matched explicit execution backends"
    )
    backend.add_argument("--reference", required=True)
    backend.add_argument("--model", required=True)
    backend.add_argument("--data", required=True)
    backend.add_argument("--out", required=True)
    backend.add_argument("--configs", help="JSON list of BackendConfig objects; default CPU")
    backend.add_argument("--labels")
    backend.add_argument("--classification-output")
    backend.add_argument("--rounds", type=int, default=5)
    backend.add_argument("--warmup", type=int, default=50)
    backend.add_argument("--repeats", type=int, default=300)
    flow = sub.add_parser(
        "workflow", help="preflight all splits, select, then evaluate held-out data"
    )
    flow.add_argument("config")
    flow.add_argument("--out", help="fresh output directory; omit for read-only preflight")
    opt = sub.add_parser("optimize", help="bounded PTQ search using development data")
    opt.add_argument("--model", required=True)
    opt.add_argument("--calibration", required=True)
    opt.add_argument("--validation", required=True)
    opt.add_argument("--out", required=True)
    opt.add_argument("--settings", help="strict JSON object; keys documented in Settings")
    opt.add_argument("--stress-suite", help="explicit input perturbation suite JSON")
    opt.add_argument("--labels", help="validation labels for explicit classification selection")
    opt.add_argument("--classification-output", help="explicit validation class-score binding")
    reuse = sub.add_parser(
        "reselect", help="apply new budgets to hash-verified measured candidates"
    )
    reuse.add_argument("--run", required=True)
    reuse.add_argument("--out", required=True)
    reuse.add_argument(
        "--budgets", required=True, help="JSON selection-budget overrides; measurements are reused"
    )
    evaluation = sub.add_parser(
        "evaluate", help="compare a candidate with its reference on new data"
    )
    evaluation.add_argument("--reference", required=True)
    evaluation.add_argument("--model", required=True)
    evaluation.add_argument("--data", required=True)
    evaluation.add_argument("--stress-suite", help="stress suite; defaults to suite saved in --run")
    evaluation.add_argument(
        "--run", help="prior optimization run; reject reused development groups"
    )
    evaluation.add_argument(
        "--labels", help="version-1 classification labels JSON keyed by sample ID"
    )
    evaluation.add_argument(
        "--classification-output", help="explicit float [batch, classes] score binding"
    )
    bridge = sub.add_parser(
        "export-ambit", help="export supported graph; verify with native ambit validate"
    )
    bridge.add_argument("--model", required=True)
    bridge.add_argument("--cases", required=True)
    bridge.add_argument("--out", required=True)
    bridge.add_argument("--name", default="kerneloom-encoder")
    bridge.add_argument(
        "--verify-with",
        help="local Ambit executable; reject export unless native validation passes",
    )
    args = parser.parse_args(argv)
    exit_status = 0
    try:
        if args.command == "doctor":
            result = doctor()
        elif args.command == "demo":
            if args.mixed_precision and not args.run:
                raise ContractError("--mixed-precision requires --run")
            result = (
                demo_run(args.out, args.architecture, mixed_precision=args.mixed_precision)
                if args.run
                else {"created": str(create_demo(args.out, args.architecture)), "synthetic": True}
            )
        elif args.command == "inspect":
            result = inspect_model(args.model)
        elif args.command == "compatibility":
            result = model_compatibility(args.model, args.data)
        elif args.command == "benchmark-backends":
            from .backend_benchmark import compare_backends
            from .backends import BackendConfig

            configs = None
            if args.configs:
                obj = read_json(args.configs)
                if not isinstance(obj, list) or not all(isinstance(c, dict) for c in obj):
                    raise ContractError("backend configs must be a JSON list of objects")
                configs = [BackendConfig(**c) for c in obj]
            report = compare_backends(
                args.reference,
                args.model,
                args.data,
                args.out,
                configs,
                labels=args.labels,
                classification_output=args.classification_output,
                rounds=args.rounds,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            result = {
                "report": str(Path(args.out) / "report.json"),
                "complete": report["complete"],
                "panels": [
                    {"config": p["config"], "status": p["status"]} for p in report["panels"]
                ],
            }
            exit_status = 0 if all(p["status"] == "ok" for p in report["panels"]) else 1
        elif args.command == "reselect":
            from .reselection import reselect

            report = reselect(args.run, args.out, read_json(args.budgets))
            result = {
                "status": report["status"],
                "selected": report["selected"],
                "timing_reused": True,
                "report": str(Path(args.out) / "report.json"),
            }
        elif args.command == "workflow":
            from .workflow import workflow

            result = workflow(args.config, args.out)
            exit_status = 1 if result.get("held_out") in {"failed", "not_run_no_selection"} else 0
        elif args.command == "optimize":
            obj = read_json(args.settings) if args.settings else {}
            if not isinstance(obj, dict):
                raise ContractError("settings must be an object")
            result = optimize(
                args.model,
                args.calibration,
                args.validation,
                args.out,
                Settings(**obj),
                labels=args.labels,
                classification_output=args.classification_output,
                stress_suite=args.stress_suite,
            )
            result = {
                "status": result["status"],
                "selected": result["selected"],
                "report": str(Path(args.out) / "report.html"),
            }
        elif args.command == "evaluate":
            result = evaluate(
                args.reference,
                args.model,
                args.data,
                args.run,
                labels=args.labels,
                classification_output=args.classification_output,
                stress_suite=args.stress_suite,
            )
        else:
            result = {
                "package": str(
                    export_ambit(
                        args.model, args.cases, args.out, args.name, verify_with=args.verify_with
                    )
                ),
                "native_validation": "passed" if args.verify_with is not None else "not_run",
                "next": "Native conformance passed; review task quality before deployment"
                if args.verify_with is not None
                else "Run the installed Ambit native CLI: ambit validate <package>",
            }
        print(json.dumps(result, indent=2, allow_nan=False))
        return exit_status
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"kerneloom: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
