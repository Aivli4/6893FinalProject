import json
import os
import sys
import time

import pandas as pd

from .config import DATA_DIR, RESULTS_DIR, STREAM_DIR, SYNTHEA_CSV, VITALS, java_home
from .synthea import LOINC_VITALS

SPARK_OUT = DATA_DIR / "spark"


def spark_session():
    home = java_home()
    if home:
        os.environ["JAVA_HOME"] = home
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[*]")
        .appName("healthmon")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def spark_history_stats(spark):
    from pyspark.sql import functions as F

    codes = spark.createDataFrame([(k, v) for k, v in LOINC_VITALS.items()], ["CODE", "vital"])
    obs = spark.read.option("header", True).csv(str(SYNTHEA_CSV / "observations.csv"))
    obs = obs.join(F.broadcast(codes), "CODE").withColumn("value", F.col("VALUE").cast("double")).dropna(subset=["value"])
    stats = obs.groupBy(F.col("PATIENT").alias("patient_id"), "vital").agg(
        F.count("value").alias("count"),
        F.mean("value").alias("mean"),
        F.stddev("value").alias("std"),
        F.percentile_approx("value", 0.5).alias("median"),
    )
    stats.write.mode("overwrite").parquet(str(SPARK_OUT / "history_stats"))
    return stats.count()


def spark_stream_stats(spark):
    from pyspark.sql import functions as F

    frame = spark.read.parquet(str(STREAM_DIR / "vitals"))
    frame = frame.withColumn("day", (F.col("t") / 1440).cast("int"))
    aggs = []
    for v in VITALS:
        aggs += [
            F.mean(v).alias(f"{v}_mean"),
            F.stddev(v).alias(f"{v}_std"),
            F.min(v).alias(f"{v}_min"),
            F.max(v).alias(f"{v}_max"),
        ]
    aggs += [
        F.mean(F.col("hr").isNull().cast("double")).alias("hr_missing"),
        F.sum("steps").alias("steps_total"),
        F.count(F.lit(1)).alias("minutes"),
    ]
    daily = frame.groupBy("patient_id", "day").agg(*aggs)
    daily.write.mode("overwrite").parquet(str(SPARK_OUT / "daily_stream_stats"))
    return frame.count(), daily.count()


def pandas_history_stats():
    obs = pd.read_csv(SYNTHEA_CSV / "observations.csv", usecols=["PATIENT", "CODE", "VALUE"], dtype=str)
    obs = obs[obs["CODE"].isin(LOINC_VITALS)]
    obs["vital"] = obs["CODE"].map(LOINC_VITALS)
    obs["value"] = pd.to_numeric(obs["VALUE"], errors="coerce")
    obs = obs.dropna(subset=["value"])
    return obs.groupby(["PATIENT", "vital"])["value"].agg(["count", "mean", "std", "median"]).reset_index()


def pandas_stream_stats():
    frames = [pd.read_parquet(p) for p in sorted((STREAM_DIR / "vitals").glob("part-*.parquet"))]
    frame = pd.concat(frames, ignore_index=True)
    frame["day"] = frame["t"] // 1440
    return frame.groupby(["patient_id", "day"])[VITALS].agg(["mean", "std", "min", "max"]), len(frame)


def run_spark_jobs(compare=False, log=print):
    SPARK_OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    t0 = time.time()
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    report["spark_startup_s"] = time.time() - t0

    t0 = time.time()
    report["history_groups"] = spark_history_stats(spark)
    report["spark_history_s"] = time.time() - t0
    t0 = time.time()
    rows, groups = spark_stream_stats(spark)
    report["stream_rows"] = rows
    report["stream_patient_days"] = groups
    report["spark_stream_s"] = time.time() - t0
    log(f"spark: history stats {report['history_groups']} groups in {report['spark_history_s']:.1f}s; "
        f"stream {rows:,} rows -> {groups} patient-days in {report['spark_stream_s']:.1f}s")

    if compare:
        t0 = time.time()
        hist = pandas_history_stats()
        report["pandas_history_s"] = time.time() - t0
        t0 = time.time()
        daily, _ = pandas_stream_stats()
        report["pandas_stream_s"] = time.time() - t0
        spark_hist = pd.read_parquet(SPARK_OUT / "history_stats").rename(columns={"patient_id": "PATIENT"})
        merged = hist.merge(spark_hist, on=["PATIENT", "vital"], suffixes=("_pd", "_sp"))
        report["history_max_mean_diff"] = float((merged["mean_pd"] - merged["mean_sp"]).abs().max())
        spark_daily = pd.read_parquet(SPARK_OUT / "daily_stream_stats").set_index(["patient_id", "day"]).sort_index()
        pd_hr = daily[("hr", "mean")].sort_index()
        report["stream_max_hr_mean_diff"] = float((pd_hr - spark_daily.loc[pd_hr.index, "hr_mean"]).abs().max())
        log(f"pandas: history {report['pandas_history_s']:.1f}s, stream {report['pandas_stream_s']:.1f}s; "
            f"max |mean diff| history {report['history_max_mean_diff']:.2e}, stream {report['stream_max_hr_mean_diff']:.2e}")
    spark.stop()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "spark_benchmark.json", "w") as f:
        json.dump(report, f, indent=2)
    return report
