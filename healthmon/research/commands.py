"""Command-line entry points for the Windows-ready research application."""

import argparse
import json
from pathlib import Path

from ..config import DEFAULT_SEED, RESULTS_DIR, ROOT

MODEL = ROOT / "models" / "closed_loop.json.gz"
BENCHMARK = RESULTS_DIR / "closed_loop_benchmark.json"


def at_least(minimum):
    def parse(value):
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return number
    return parse


def add_commands(sub):
    train = sub.add_parser("train-loop", help="Train a world model and RL policy, then evaluate on held-out cohorts")
    train.add_argument("--train-patients", type=at_least(12), default=120)
    train.add_argument("--validation-patients", type=at_least(4), default=56)
    train.add_argument("--test-patients", type=at_least(4), default=64)
    train.add_argument("--epochs", type=at_least(1), default=4)
    train.add_argument("--seed", type=at_least(0), default=DEFAULT_SEED)
    train.add_argument("--model", type=Path, default=MODEL)
    train.add_argument("--benchmark", type=Path, default=BENCHMARK)
    train.set_defaults(research_command=train_command)

    demo = sub.add_parser("demo-loop", help="Run synthetic patients and build an interactive, offline trace")
    demo.add_argument("--seed", type=at_least(0), default=DEFAULT_SEED)
    demo.add_argument("--patients", type=at_least(1), default=6)
    demo.add_argument("--scenario", choices=("showcase", "standard", "compound", "novel"), default="showcase")
    demo.add_argument("--model", type=Path, default=MODEL)
    demo.add_argument("--benchmark", type=Path, default=BENCHMARK)
    demo.add_argument("--out", type=Path, default=ROOT / "demo")
    demo.set_defaults(research_command=demo_command)


def train_command(args):
    from .study import print_benchmark, train_study

    report = train_study(args.model, args.benchmark, args.seed, args.train_patients, args.validation_patients,
                         args.test_patients, args.epochs)
    print_benchmark(report)
    print(f"Model: {args.model}\nBenchmark: {args.benchmark}")


def demo_command(args):
    from .data import make_cohort
    from .loop import run_patient
    from .study import load_model, write_json

    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}. Run train-loop first.")
    world, policy, metadata = load_model(args.model)
    patients = []
    for patient in make_cohort("demo", args.patients, args.seed, mode=args.scenario):
        run = run_patient(patient, world, policy, trace=True)
        patients.append({
            "id": patient.profile.patient_id, "age": patient.profile.age,
            "conditions": patient.profile.condition_flags(), "choices": run.trace, "scenario": patient.mode,
            "alerts": run.alarms, "reviews": run.reviews, "queries": run.queries,
            "events": [{"name": e.kind, "start": e.start, "end": e.end, "anomaly": e.is_anomaly}
                       for e in patient.events],
        })
    report = None
    understanding = None
    if args.benchmark.is_file():
        candidate = json.loads(args.benchmark.read_text(encoding="utf-8"))
        if candidate["design"] == metadata:
            report = candidate["test"]
            understanding = candidate.get("understanding")
    payload = {"model": metadata, "demo_seed": args.seed, "patients": patients,
               "benchmark": report, "understanding": understanding}
    write_json(args.out / "closed_loop_trace.json", payload)
    template = (ROOT / "app" / "research_dashboard.html").read_text(encoding="utf-8")
    html_data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    view = args.out / "index.html"
    view.write_text(template.replace("__RESEARCH_DATA__", html_data), encoding="utf-8")
    print(f"Simulated {len(patients)} patients. Dashboard: {view.absolute()}")
