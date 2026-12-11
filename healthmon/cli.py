import argparse
import warnings

from .config import DEFAULT_DAYS, DEFAULT_SEED


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    parser = argparse.ArgumentParser(prog="healthmon", description="Traditional vs autonomous personalized health monitoring")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Load Synthea CSVs into patient profiles (SQLite + Parquet)")

    sim = sub.add_parser("simulate", help="Generate labelled real-time vital-sign streams")
    sim.add_argument("--days", type=int, default=DEFAULT_DAYS)
    sim.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sim.add_argument("--anomaly-prob", type=float, default=0.5)
    sim.add_argument("--limit", type=int, default=None)
    sim.add_argument("--workers", type=int, default=8)

    for name, help_text in [
        ("main", "Run System A vs System B on all patients"),
        ("sweep", "Operating-point sweep for both systems"),
        ("ablation", "Agent component ablations"),
        ("coldstart", "Warm-up length x medical history study"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--workers", type=int, default=8)

    llm = sub.add_parser("llm", help="Compare rule policy and Claude policy on a patient subset")
    llm.add_argument("--patients", type=int, default=50)
    llm.add_argument("--threads", type=int, default=8)
    llm.add_argument("--workers", type=int, default=8)
    llm.add_argument("--model", default=None)
    llm.add_argument("--effort", default=None)

    spark = sub.add_parser("spark", help="PySpark batch aggregation over Synthea and stream data")
    spark.add_argument("--compare", action="store_true", help="Also time the equivalent pandas job")

    sub.add_parser("figures", help="Render result figures")

    from .research.commands import add_commands

    add_commands(sub)

    allp = sub.add_parser("all", help="ingest, simulate, main, sweep, ablation, coldstart, figures")
    allp.add_argument("--workers", type=int, default=8)
    allp.add_argument("--with-llm", action="store_true")
    allp.add_argument("--with-spark", action="store_true")

    args = parser.parse_args(argv)
    if hasattr(args, "research_command"):
        args.research_command(args)
        return

    if args.command == "ingest":
        from .pipeline import ingest

        ingest()
    elif args.command == "simulate":
        from .pipeline import simulate

        simulate(days=args.days, seed=args.seed, anomaly_prob=args.anomaly_prob, limit=args.limit, workers=args.workers)
    elif args.command in ("main", "sweep", "ablation", "coldstart"):
        from . import experiments

        result = getattr(experiments, f"exp_{args.command}")(workers=args.workers)
        print(summary_table(result))
    elif args.command == "llm":
        from .experiments import exp_llm

        kwargs = {k: v for k, v in {"model": args.model, "effort": args.effort}.items() if v}
        print(summary_table(exp_llm(n=args.patients, threads=args.threads, workers=args.workers, llm_kwargs=kwargs)))
    elif args.command == "spark":
        from .spark_jobs import run_spark_jobs

        run_spark_jobs(compare=args.compare)
    elif args.command == "figures":
        from .plots import make_all

        make_all()
    elif args.command == "all":
        from . import experiments
        from .pipeline import ingest, simulate
        from .plots import make_all

        ingest()
        simulate(workers=args.workers)
        if args.with_spark:
            from .spark_jobs import run_spark_jobs

            run_spark_jobs(compare=True)
        for name in ("main", "sweep", "ablation", "coldstart"):
            print(summary_table(getattr(experiments, f"exp_{name}")(workers=args.workers)))
        if args.with_llm:
            print(summary_table(experiments.exp_llm(workers=args.workers)))
        make_all()


def summary_table(metrics):
    cols = [
        "system",
        "event_recall",
        "alarm_precision",
        "false_alarms_per_patient_day",
        "normal_patient_false_alarm_rate",
        "median_delay_min",
        "personalized_recall",
        "patient_f1",
    ]
    return metrics[[c for c in cols if c in metrics]].round(3).to_string(index=False)


if __name__ == "__main__":
    main()
