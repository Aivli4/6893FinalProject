import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import db
from .config import DB_PATH, EVAL_START, RESULTS_DIR
from .environment import PatientEnvironment
from .evaluation import evaluate
from .monitors.agent import AgentConfig, AutonomousAgent, make_policy
from .monitors.threshold import ThresholdConfig, ThresholdMonitor
from .pipeline import PROCESSED_DIR, events_from_frame, iter_part, load_events, load_meta, load_patient_frame, manifest, part_files

_CONTEXT = {}


def threshold_spec(name, **kwargs):
    return {"name": name, "type": "threshold", "config": ThresholdConfig(**kwargs)}


def agent_spec(name, **kwargs):
    return {"name": name, "type": "agent", "config": AgentConfig(name=name, **kwargs)}


def _context():
    if not _CONTEXT:
        conn = db.connect()
        _CONTEXT["profiles"] = {p.patient_id: p for p in db.load_profiles(conn)}
        conn.close()
        _CONTEXT["events"] = load_events()
        _CONTEXT["meta"] = load_meta()
    return _CONTEXT["events"], _CONTEXT["meta"], _CONTEXT["profiles"]


def _case_summary(system, pid, case):
    return {
        "system": system,
        "patient_id": pid,
        "t_open": case["t_open"],
        "t_close": case["t_close"],
        "vitals": ",".join(case["vitals"]),
        "severity": case["severity"],
        "decision": case["decision"],
        "explanation": case["explanation"],
        "actions": "-".join(s["action"] for s in case["steps"]),
        "n_steps": len(case["steps"]),
        "sources": ",".join(sorted({s.get("source", "") for s in case["steps"]})),
    }


def _run_part(args):
    path, specs, run_id, db_path, patient_ids = args
    events, meta, profiles = _context()
    conn = db.connect(db_path)
    agents = {}
    for spec in specs:
        if spec["type"] == "agent":
            agents[spec["name"]] = AutonomousAgent(spec["config"], make_policy(spec["config"]), conn, run_id, spec["name"])
    alarms, cases = [], []
    for pid, frame, evs, seed, profile in iter_part(path, events, meta, profiles):
        if patient_ids is not None and pid not in patient_ids:
            continue
        for spec in specs:
            if spec["type"] == "threshold":
                found = ThresholdMonitor(spec["config"]).run(frame, pid, start=EVAL_START)
            else:
                env = PatientEnvironment(frame, evs, seed)
                found, found_cases, _, _ = agents[spec["name"]].run(frame, profile, env, pid)
                cases += [_case_summary(spec["name"], pid, c) for c in found_cases]
            for a in found:
                a["system"] = spec["name"]
            alarms += found
            if db_path != ":memory:":
                db.save_alarms(conn, run_id, spec["name"], found)
    conn.close()
    return alarms, cases


def run_systems(specs, run_id, persist=False, patient_ids=None, workers=8):
    if persist:
        conn = db.connect()
        for spec in specs:
            db.clear_run(conn, run_id, spec["name"])
        conn.close()
    ids = set(patient_ids) if patient_ids is not None else None
    tasks = [(p, specs, run_id, str(DB_PATH) if persist else ":memory:", ids) for p in part_files()]
    alarms, cases = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for a, c in pool.map(_run_part, tasks):
            alarms += a
            cases += c
    alarms = pd.DataFrame(alarms, columns=["patient_id", "t", "source", "reason", "system"])
    cases = pd.DataFrame(cases)
    return alarms, cases


def patients_frame(patient_ids=None):
    frame = pd.read_parquet(PROCESSED_DIR / "profiles.parquet")
    simulated = set(load_meta()["patient_id"])
    frame = frame[frame["patient_id"].isin(simulated)]
    if patient_ids is not None:
        frame = frame[frame["patient_id"].isin(set(patient_ids))]
    return frame.reset_index(drop=True)


def score(specs, alarms, patient_ids=None):
    events = load_events()
    patients = patients_frame(patient_ids)
    end = manifest()["days"] * 1440
    rows, kinds, benign, detections = [], [], [], []
    for spec in specs:
        metrics, per_kind, benign_kind, detection, _ = evaluate(alarms, events, patients, EVAL_START, end, spec["name"])
        config = {k: v for k, v in asdict(spec["config"]).items() if k != "name"}
        rows.append({"system": spec["name"], "type": spec["type"], **metrics, "config": json.dumps(config)})
        kinds.append(per_kind.assign(system=spec["name"]))
        benign.append(benign_kind.assign(system=spec["name"]))
        detections.append(detection.assign(system=spec["name"]))
    return pd.DataFrame(rows), pd.concat(kinds), pd.concat(benign), pd.concat(detections)


def _save(name, **frames):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for key, frame in frames.items():
        frame.to_csv(RESULTS_DIR / f"{name}_{key}.csv", index=False)


MAIN_SPECS = [threshold_spec("A_threshold"), agent_spec("B_agent")]


def exp_main(workers=8, log=print):
    start = time.time()
    alarms, cases = run_systems(MAIN_SPECS, "main", persist=True, workers=workers)
    metrics, kinds, benign, detection = score(MAIN_SPECS, alarms)
    _save("main", metrics=metrics, per_kind=kinds, benign=benign, detection=detection, cases=cases, alarms=alarms)
    log(f"main experiment done in {time.time() - start:.1f}s")
    return metrics


def sweep_specs():
    specs = []
    for persistence in (1, 3):
        for strictness in (-2, -1, 0, 1, 2, 3, 4):
            specs.append(threshold_spec(f"A_s{strictness:+d}_p{persistence}", strictness=strictness, persistence_scale=persistence))
    for z in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        specs.append(agent_spec(f"B_z{z:.1f}", z_trigger=z, cusum_k=z / 2.0, z_severe=max(6.0, 2 * z)))
    return specs


def exp_sweep(workers=8, log=print):
    start = time.time()
    specs = sweep_specs()
    alarms, _ = run_systems(specs, "sweep", workers=workers)
    metrics, kinds, _, _ = score(specs, alarms)
    _save("sweep", metrics=metrics, per_kind=kinds)
    log(f"sweep done in {time.time() - start:.1f}s")
    return metrics


ABLATIONS = [
    ("B_full", {}),
    ("B_no_history", {"use_history": False}),
    ("B_population_baseline", {"personalized": False}),
    ("B_no_trend", {"use_trend": False}),
    ("B_no_recheck_investigate", {"use_active": False}),
    ("B_no_memory", {"use_memory": False}),
    ("B_no_safety", {"use_safety": False}),
]


def exp_ablation(workers=8, log=print):
    start = time.time()
    specs = [agent_spec(name, **kw) for name, kw in ABLATIONS]
    alarms, cases = run_systems(specs, "ablation", workers=workers)
    metrics, kinds, benign, _ = score(specs, alarms)
    actions = cases.groupby("system")["n_steps"].agg(["count", "mean"]).rename(columns={"count": "cases", "mean": "steps_per_case"}).reset_index()
    metrics = metrics.merge(actions, on="system", how="left")
    _save("ablation", metrics=metrics, per_kind=kinds, benign=benign)
    log(f"ablation done in {time.time() - start:.1f}s")
    return metrics


def exp_coldstart(workers=8, log=print):
    start = time.time()
    specs = []
    for hours in (0, 1, 3, 6, 12, 24):
        for history in (True, False):
            specs.append(agent_spec(f"B_w{hours}_{'hist' if history else 'nohist'}", warmup_hours=hours, use_history=history))
    alarms, _ = run_systems(specs, "coldstart", workers=workers)
    metrics, kinds, _, _ = score(specs, alarms)
    metrics["warmup_hours"] = [json.loads(c)["warmup_hours"] for c in metrics["config"]]
    metrics["use_history"] = [json.loads(c)["use_history"] for c in metrics["config"]]
    _save("coldstart", metrics=metrics, per_kind=kinds)
    log(f"cold start done in {time.time() - start:.1f}s")
    return metrics


def llm_subset(n=50, seed=7):
    events = load_events()
    meta = load_meta()
    rng = np.random.default_rng(seed)
    anomalies = events[events["is_anomaly"] == 1]
    chosen = []
    per_kind = max(1, int(round(n * 0.6 / anomalies["kind"].nunique())))
    for kind, g in anomalies.groupby("kind"):
        ids = sorted(g["patient_id"].unique())
        chosen += list(rng.choice(ids, size=min(per_kind, len(ids)), replace=False))
    negatives = sorted(set(meta["patient_id"]) - set(anomalies["patient_id"]))
    with_benign = sorted(set(events.loc[events["is_anomaly"] == 0, "patient_id"]) & set(negatives))
    rest = n - len(chosen)
    chosen += list(rng.choice(with_benign, size=min(rest, len(with_benign)), replace=False))
    return sorted(set(chosen))


def _run_llm_patient(args):
    pid, spec_name, run_id, llm_kwargs, cache = args
    events, meta, profiles = _context()
    from .monitors.llm import ClaudePolicy
    from .monitors.policies import RulePolicy

    config = AgentConfig(name=spec_name, policy="claude")
    policy = ClaudePolicy(fallback=RulePolicy(config.z_trigger, config.z_severe, config.use_memory, config.use_active), cache=cache, **llm_kwargs)
    conn = db.connect()
    agent = AutonomousAgent(config, policy, conn, run_id, spec_name)
    frame = load_patient_frame(pid, meta)
    evs = events_from_frame(events[events["patient_id"] == pid])
    seed = int(meta.loc[meta["patient_id"] == pid, "seed"].iloc[0])
    env = PatientEnvironment(frame, evs, seed)
    alarms, cases, _, _ = agent.run(frame, profiles[pid], env, pid)
    for a in alarms:
        a["system"] = spec_name
    db.save_alarms(conn, run_id, spec_name, alarms)
    conn.close()
    return alarms, [_case_summary(spec_name, pid, c) for c in cases], policy.stats, policy.keys_used


def run_llm_agent(patient_ids, run_id="llm", spec_name="B_agent_claude", threads=8, llm_kwargs=None, log=print):
    from .monitors.llm import LLMCache

    cache = LLMCache()
    conn = db.connect()
    db.clear_run(conn, run_id, spec_name)
    conn.close()
    alarms, cases, keys = [], [], set()
    stats = {"calls": 0, "cache_hits": 0, "errors": 0, "fallbacks": 0}
    done = 0
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for a, c, s, k in pool.map(_run_llm_patient, [(pid, spec_name, run_id, llm_kwargs or {}, cache) for pid in patient_ids]):
            alarms += a
            cases += c
            keys |= k
            for key in stats:
                stats[key] += s[key]
            done += 1
            if done % 5 == 0:
                log(f"  claude agent: {done}/{len(patient_ids)} patients, {stats['calls']} API calls, {stats['cache_hits']} cache hits")
    usage = cache.usage_summary(keys)
    return pd.DataFrame(alarms, columns=["patient_id", "t", "source", "reason", "system"]), pd.DataFrame(cases), stats, usage


def exp_llm(n=50, threads=8, workers=8, llm_kwargs=None, log=print):
    start = time.time()
    _context()
    ids = llm_subset(n)
    base_specs = [threshold_spec("A_threshold"), agent_spec("B_agent_rule")]
    base_alarms, base_cases = run_systems(base_specs, "llm", persist=True, patient_ids=ids, workers=workers)
    llm_alarms, llm_cases, stats, usage = run_llm_agent(ids, llm_kwargs=llm_kwargs, threads=threads, log=log)
    specs = base_specs + [agent_spec("B_agent_claude", policy="claude")]
    alarms = pd.concat([base_alarms, llm_alarms], ignore_index=True)
    cases = pd.concat([base_cases, llm_cases], ignore_index=True)
    metrics, kinds, benign, detection = score(specs, alarms, ids)
    _save("llm", metrics=metrics, per_kind=kinds, benign=benign, detection=detection, cases=cases)
    with open(RESULTS_DIR / "llm_usage.json", "w") as f:
        json.dump({"patients": ids, "stats": stats, "usage": usage, "seconds": time.time() - start}, f, indent=2)
    log(f"llm experiment done in {time.time() - start:.1f}s; stats {stats}; usage {usage}")
    return metrics
