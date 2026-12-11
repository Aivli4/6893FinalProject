"""Train, validate, serialize and benchmark the closed-loop simulator."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..config import EVAL_START, MINUTES_PER_DAY
from ..db import connect
from ..monitors.agent import AgentConfig, AutonomousAgent, make_policy
from ..monitors.threshold import ThresholdMonitor
from .data import CLINICAL_HYPOTHESES, HYPOTHESES, RISK, make_cohort
from .loop import QPolicy, RunResult, run_patient
from .patient_model import PatientModel, labels
from .world import CaseBank, WorldModel, probabilities

MODEL_VERSION = 3
PREVIOUS_MODEL = Path(__file__).resolve().parents[2] / "models" / "closed_loop_v2.json.gz"


def write_json(path, data, compressed=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        opener = gzip.open if compressed else open
        with opener(name, "wt", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":") if compressed else None,
                      indent=None if compressed else 2)
            stream.write("\n")
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def save_model(path, world, policy, metadata):
    cases = world.cases
    write_json(path, {
        "version": MODEL_VERSION, "metadata": metadata,
        "world": {"coefficients": world.coefficients.tolist(), "prevalence": world.prevalence.tolist(),
                  "dynamics": {k: v.tolist() for k, v in world.dynamics.items()},
                  "responses": {k: v.tolist() for k, v in world.responses.items()},
                  "forecast_heads": {k: v.tolist() for k, v in world.forecast_heads.items()},
                  "forecast_weights": world.forecast_weights,
                  "patient_model": None if world.patient_model is None else world.patient_model.serializable(),
                  "cases": {"features": cases.features.tolist(), "states": cases.states.tolist(),
                            "patients": cases.patient_ids, "minutes": cases.minutes.tolist(),
                            "background": None if cases.background is None else cases.background.tolist()}},
        "policy": {"scale": policy.scale, "escalation_bias": policy.escalation_bias,
                   "values": [[state, value.tolist(), policy.counts[state].tolist()]
                              for state, value in sorted(policy.values.items())]},
    }, compressed=True)


def load_model(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("version") not in (2, MODEL_VERSION):
        raise ValueError("Unsupported closed-loop model version")
    w, p = data["world"], data["policy"]
    c = w["cases"]
    background = c.get("background")
    bank = CaseBank(np.asarray(c["features"], dtype=np.float32), np.asarray(c["states"]),
                    tuple(c["patients"]), np.asarray(c["minutes"]),
                    None if background is None else np.asarray(background, dtype=np.float32))
    world = WorldModel(np.asarray(w["coefficients"], dtype=np.float32), np.asarray(w["prevalence"]),
                       {int(k): np.asarray(v) for k, v in w["dynamics"].items()},
                       {int(k): np.asarray(v) for k, v in w["responses"].items()}, bank,
                       {int(k): np.asarray(v, dtype=np.float32) for k, v in w["forecast_heads"].items()},
                       {int(k): v for k, v in w["forecast_weights"].items()},
                       PatientModel.restore(w["patient_model"]) if w.get("patient_model") is not None else None)
    policy = QPolicy({tuple(state): np.asarray(value) for state, value, _ in p["values"]},
                     {tuple(state): np.asarray(count) for state, _, count in p["values"]},
                     p["scale"], p["escalation_bias"])
    return world, policy, data["metadata"]


class _RuleEnvironment:
    """The original rules use the exact same sensors and check-in outcomes in this study."""

    def __init__(self, patient):
        self.patient = patient

    def recheck(self, t, vitals):
        from ..config import VITALS

        t = min(t, len(self.patient.fresh_values) - 1)
        return {v: round(float(self.patient.fresh_values[t, VITALS.index(v)]), 2) for v in vitals}

    def investigate(self, t):
        t = min(t, len(self.patient.checkin) - 1)
        return ("No response", "Feeling okay", "I was walking or adjusting the strap", "I feel unwell")[
            self.patient.checkin[t]]


def run_rule(patient):
    conn = connect(":memory:")
    try:
        config = AgentConfig()
        agent = AutonomousAgent(config, make_policy(config), conn, "closed-loop-benchmark")
        alarms, cases, _, _ = agent.run(patient.frame, patient.profile, _RuleEnvironment(patient),
                                        patient.profile.patient_id)
    finally:
        conn.close()
    actions = [s["action"] for c in cases for s in c["steps"]]
    return RunResult(alarms=[{"minute": a["t"], "source": a["source"]} for a in alarms],
                     queries=[actions.count("RECHECK"), actions.count("INVESTIGATE")],
                     minutes_observed=len(patient.frame) - EVAL_START)


def run_threshold(patient):
    alarms = ThresholdMonitor().run(patient.frame, patient.profile.patient_id, start=EVAL_START)
    return RunResult(alarms=[{"minute": a["t"], "source": a["source"]} for a in alarms],
                     minutes_observed=len(patient.frame) - EVAL_START)


def measure(patients, runs, include_reward=False):
    events = detected = accurate = false = duplicates = safety = rechecks = checkins = 0
    alarms = 0
    delay_values = []
    per_kind = defaultdict(lambda: [0, 0])
    for patient, run in zip(patients, runs):
        first = {}
        windows = patient.alarm_windows()
        for alarm in run.alarms:
            if EVAL_START <= alarm["minute"] < len(patient.event_ids):
                alarms += 1
                safety += alarm["source"] == "safety"
                active = [eid for eid, (start, stop) in windows.items() if start <= alarm["minute"] < stop]
                if not active:
                    false += 1
                else:
                    accurate += 1
                    duplicates += all(eid in first for eid in active)
                    for eid in active:
                        first.setdefault(eid, alarm["minute"])
        for event in patient.events:
            if event.is_anomaly:
                events += 1
                per_kind[event.kind][0] += 1
                if event.event_id in first:
                    detected += 1
                    per_kind[event.kind][1] += 1
                    delay_values.append(first[event.event_id] - event.start)
        rechecks += run.queries[0]
        checkins += run.queries[1]
    patient_days = sum(run.minutes_observed for run in runs) / MINUTES_PER_DAY
    result = {"patients": len(patients), "events": events, "detected": detected,
              "event_recall": round(detected / events, 4) if events else None,
              "false_alerts_per_patient_day": round(false / patient_days, 4),
              "alert_precision": round(accurate / alarms, 4) if alarms else None,
              "median_delay_minutes": float(np.median(delay_values)) if delay_values else None,
              "p90_delay_minutes": round(float(np.percentile(delay_values, 90)), 2) if delay_values else None,
              "alerts": alarms, "false_alerts": false, "duplicate_alerts": duplicates, "safety_alerts": safety,
              "rechecks": rechecks, "checkins": checkins, "queries_per_patient_day": round((rechecks + checkins) / patient_days, 4),
              "per_kind": {key: {"events": counts[0], "detected": counts[1]}
                           for key, counts in sorted(per_kind.items())}}
    if include_reward:
        result["reward_per_patient"] = round(float(np.mean([run.total_reward for run in runs])), 4)
    return result


def _context_readings(world, patients):
    if world.patient_model is None:
        return [None] * len(patients)
    return [(*world.patient_model.predict(p.evidence), world.patient_model.reference_risk(p.evidence.features))
            for p in patients]


def _batch(patients, world, policy, readings, caches, use_cases=True, context=None):
    if context is None:
        context = _context_readings(world, patients)
    return [run_patient(p, world, policy, use_cases=use_cases, readings=x, case_cache=cache, context_readings=z)
            for p, x, cache, z in zip(patients, readings, caches, context)]


def _selection(metrics):
    # Rewards guide training. Model selection explicitly penalizes misses first,
    # then trades off alarms and query burden on the validation cohort alone.
    miss = metrics["events"] - metrics["detected"]
    return (10.5 * miss + 1.05 * metrics["false_alerts"] + 0.16 * metrics["duplicate_alerts"] +
            0.035 * metrics["rechecks"] + 0.065 * metrics["checkins"] +
            0.15 * (metrics["median_delay_minutes"] or 0) + 0.035 * (metrics["p90_delay_minutes"] or 0))


def train_model(train, validation, seed, epochs, log=print, previous=None):
    world = WorldModel.fit(train, seed, contextual=True)
    rng = np.random.default_rng(seed + 91)
    learner = QPolicy(scale=1.0)
    train_readings = [world.predict_readings(p.evidence.features) for p in train]
    val_readings = [world.predict_readings(p.evidence.features) for p in validation]
    if previous is not None:
        world.patient_model.reference_coefficients = previous[0].coefficients
    world.patient_model.calibrate(validation, val_readings)
    train_context = _context_readings(world, train)
    val_context = _context_readings(world, validation)
    for horizon, coeff in world.forecast_heads.items():
        numerator = denominator = 0.0
        for patient, reading in zip(validation, val_readings):
            t = np.arange(EVAL_START, len(reading) - horizon, 15)
            y = patient.states[t + horizon] >= RISK
            markov = (reading[t] @ world.dynamics[horizon])[:, RISK:].sum(axis=1)
            from_context = probabilities(patient.evidence.features[t] @ coeff[1:] + coeff[0])[:, RISK:].sum(axis=1)
            delta = from_context - markov
            numerator += float(delta @ (y - markov))
            denominator += float(delta @ delta)
        world.forecast_weights[horizon] = float(np.clip(numerator / max(denominator, 1e-9), 0.0, 1.0))
    tr_cache = [{} for _ in train]
    val_cache = [{} for _ in validation]
    reference = measure(validation, _batch(validation, world, QPolicy(), val_readings, val_cache,
                                            context=val_context), True)
    log(f"Validation planner: {reference['detected']}/{reference['events']} detected, "
        f"{reference['false_alerts']} false alerts")
    attempts = []
    best_key = None
    best = None
    for epoch in range(1, epochs + 1):
        rewards = []
        for i in rng.permutation(len(train)):
            run = run_patient(train[i], world, learner, train=True, rng=rng,
                              exploration=max(0.045, 0.17 / epoch**0.5),
                              readings=train_readings[i], case_cache=tr_cache[i], context_readings=train_context[i])
            rewards.append(run.total_reward)
        log(f"Epoch {epoch}/{epochs}: {len(learner.values)} policy states, mean training reward {np.mean(rewards):.2f}")
        for scale, bias in ((0.40, 0.0), (0.75, 0.0), (1.0, 0.0), (0.75, 0.40), (0.75, 0.80), (1.0, 0.55)):
            candidate = QPolicy(learner.values, learner.counts, scale, bias)
            metrics = measure(validation, _batch(validation, world, candidate, val_readings, val_cache,
                                                 context=val_context), True)
            key = (_selection(metrics), -metrics["detected"], metrics["false_alerts"], scale)
            attempts.append({"epoch": epoch, "scale": scale, "bias": bias, "selection_cost": round(key[0], 5),
                             "validation": metrics})
            if best_key is None or key < best_key:
                best_key = key
                best = (QPolicy({s: q.copy() for s, q in learner.values.items()},
                                {s: n.copy() for s, n in learner.counts.items()}, scale, bias), attempts[-1])
    selected, selection = best
    return world, selected, {"planner": reference, "selected": selection, "candidates": attempts}


def benchmark(patients, world, policy, previous=None):
    readings = [world.predict_readings(p.evidence.features) for p in patients]
    caches = [{} for _ in patients]
    context = _context_readings(world, patients)
    policies = [
        ("fixed_threshold", [run_threshold(p) for p in patients], False),
        ("original_rule_agent", [run_rule(p) for p in patients], False),
        ("world_model_planner", _batch(patients, world, QPolicy(), readings, caches, context=context), True),
        ("closed_loop", _batch(patients, world, policy, readings, caches, context=context), True),
        ("closed_loop_no_similar_cases", _batch(patients, world, policy, readings, caches, False, context=context), True),
    ]
    if previous is not None:
        old, old_policy, _ = previous
        old_readings = [old.predict_readings(p.evidence.features) for p in patients]
        policies.insert(2, ("previous_closed_loop",
                            _batch(patients, old, old_policy, old_readings, [{} for _ in patients]), True))
    return {key: measure(patients, runs, include_reward) for key, runs, include_reward in policies}


def _average_precision(target, prediction):
    if target.sum() == 0:
        return None
    order = np.argsort(-prediction, kind="stable")
    sorted_pred = prediction[order]
    hit = np.cumsum(target[order])
    threshold = np.flatnonzero(np.r_[sorted_pred[1:] != sorted_pred[:-1], True])
    increments = np.diff(np.r_[0, hit[threshold]])
    return round(float(np.sum(increments * hit[threshold] / (threshold + 1)) / hit[-1]), 5)


def score_understanding(patients, world, previous):
    actual, modeled, fused, baseline = [], [], [], []
    for patient in patients:
        t = slice(EVAL_START, None, 10)
        actual.append(labels(patient)[t])
        pred, _ = world.patient_model.predict(patient.evidence)
        modeled.append(pred[t])
        ours = world.predict_readings(patient.evidence.features[t])[:, RISK:].sum(axis=1)
        reference = world.patient_model.reference_risk(patient.evidence.features[t])
        fused.append(world.patient_model.combine(ours, pred[t], reference))
        if previous:
            baseline.append(previous[0].predict_readings(patient.evidence.features[t])[:, RISK:].sum(axis=1))
    target, pred = np.concatenate(actual), np.concatenate(modeled)
    has_context = target[:, CLINICAL_HYPOTHESES:-1].any(axis=1)
    result = {"snapshots": len(pred), "context_snapshots": int(has_context.sum()),
              "coexisting_snapshots": int((has_context & target[:, -1]).sum()),
              "hypothesis_average_precision": {name: _average_precision(target[:, i], pred[:, i])
                                               for i, name in enumerate(HYPOTHESES)}}
    for key, values in (("previous", baseline), ("current", fused)):
        if values:
            risk = np.concatenate(values)
            result[key] = {"risk_brier": round(float(np.mean((risk - target[:, -1])**2)), 5),
                           "risk_average_precision": _average_precision(target[:, -1], risk),
                           "risk_ap_when_context_present": _average_precision(target[has_context, -1], risk[has_context])}
    return result


def score_forecasts(patients, world):
    """Compare risk forecasts with persistence using the same starting readings."""
    errors = {horizon: [0.0, 0.0, 0] for horizon in (15, 60)}
    for patient in patients:
        reading = world.predict_readings(patient.evidence.features)
        for horizon, totals in errors.items():
            t = np.arange(EVAL_START, len(reading) - horizon, 15)
            observed = patient.states[t + horizon] >= RISK
            forecast = world.forecast(reading[t], patient.evidence.features[t], horizon)[:, RISK:].sum(axis=1)
            persistence = reading[t, RISK:].sum(axis=1)
            totals[0] += float(np.sum((forecast - observed)**2))
            totals[1] += float(np.sum((persistence - observed)**2))
            totals[2] += len(t)
    return {str(h): {"forecast_brier": round(err / n, 5), "persistence_brier": round(ref / n, 5),
                     "snapshots": n} for h, (err, ref, n) in errors.items()}


def train_study(model_path, report_path, seed, train_count, validation_count, test_count, epochs, log=print):
    log(f"Generating {train_count} training and {validation_count} validation patients")
    train = make_cohort("train", train_count, seed, mode="mixed")
    validation = make_cohort("validation", validation_count, seed, mode="mixed")
    previous = load_model(PREVIOUS_MODEL) if PREVIOUS_MODEL.is_file() else None
    world, policy, validation_results = train_model(train, validation, seed, epochs, log, previous)
    metadata = {"seed": seed, "train_patients": train_count, "validation_patients": validation_count,
                "test_patients_per_cohort": test_count, "epochs": epochs,
                "selected_epoch": validation_results["selected"]["epoch"], "patient_model": "factorized",
                "training_scenarios": "standard_and_compound"}
    save_model(model_path, world, policy, metadata)
    report = {"design": metadata, "validation": validation_results, "test": {}, "forecasts": {}, "understanding": {}}
    for split, mode, shifted in (("test", "standard", False), ("shifted", "standard", True),
                                 ("complex", "compound", False), ("novel", "novel", True)):
        log(f"Evaluating {split} cohort ({test_count} patients)")
        patients = make_cohort(split, test_count, seed, shifted=shifted, mode=mode)
        report["test"][split] = benchmark(patients, world, policy, previous)
        report["forecasts"][split] = score_forecasts(patients, world)
        report["understanding"][split] = score_understanding(patients, world, previous)
    write_json(report_path, report)
    return report


def print_benchmark(report):
    for split, variants in report["test"].items():
        print(f"\n{split}:")
        for key, m in variants.items():
            print(f"  {key:29}  {m['detected']:2}/{m['events']:2}  "
                  f"false/day {m['false_alerts_per_patient_day']:.3f}   "
                  f"delay {str(m['median_delay_minutes']):>5} min   queries/day {m['queries_per_patient_day']:.2f}")
