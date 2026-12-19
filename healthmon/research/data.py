"""Synthetic cohorts, policy-visible evidence, and simulator-only outcomes."""

from dataclasses import dataclass

import numpy as np

from ..config import EVAL_START, VITALS
from ..environment import RECHECK_NOISE
from ..monitors.features import FeatureConfig, compute_features, directional, fit_baseline, safety_flags
from ..scenarios import ANOMALY_KINDS, BENIGN_KINDS
from ..simulator import HealthStateEngine, patient_seed
from ..profile import PatientProfile
from .composite import CompositeEngine

STATES = ("stable", "exercise", "sleep_loss", "sensor_problem", "acute", "gradual", "subtle")
RISK = 4
EVENT_STATE = {
    "exercise": 1, "sleep_deprivation": 2, "sensor_noise": 3, "missing_data": 3,
    "sudden_tachycardia": 4, "acute_hypoxemia": 4, "hypertensive_episode": 4,
    "gradual_deterioration": 5, "subtle_deviation": 6,
}
PROFILE_FLAGS = ("hypertension", "copd", "afib", "sleep_apnea", "beta_blocker", "heart_failure")
RECHECK_TEXT = ("Near baseline", "Still deviating", "Still far from baseline")
CHECKIN_TEXT = ("No response", "No significant change reported", "Activity, rest, or device issue reported", "Symptoms reported")
REVIEW_DELAY = 30
HYPOTHESES = (*ANOMALY_KINDS, "exercise", "sleep_deprivation", "sensor_problem")
CLINICAL_HYPOTHESES = len(ANOMALY_KINDS)


def make_profile(patient_id, rng, shifted=False):
    age = int(rng.integers(48 if shifted else 25, 91))
    health = 0.6 + (age - 25) / 100 + 0.20 * shifted
    flags = {k: bool(rng.random() < p * health)
             for k, p in zip(PROFILE_FLAGS, (0.46, 0.19, 0.13, 0.21, 0.21, 0.12))}
    centers = {
        "hr": 73 - 6 * flags["beta_blocker"], "sbp": 120 + 19 * flags["hypertension"],
        "dbp": 76 + 8 * flags["hypertension"], "spo2": 97.5 - 4.0 * flags["copd"],
    }
    history = {}
    for vital, center in centers.items():
        spread = 1.2 if vital == "spo2" else 6.0
        count = int(rng.integers(1, 10))
        value = float(np.median(rng.normal(center, spread, count)))
        history[vital] = {"median": value, "mean": value, "std": spread, "last": value,
                          "count": count, "last_date": "2026-10-01"}
    return PatientProfile(patient_id, age, str(rng.choice(["F", "M"])), flags=flags, history=history)


def _feature_matrix(feats, profile):
    dz = np.nan_to_num(feats[[f"{v}_dz" for v in VITALS]].to_numpy())
    severity = dz.max(axis=1)
    mins = feats[[f"{v}_dev_min" for v in VITALS]].to_numpy().max(axis=1)
    slope = np.nan_to_num(feats[[f"{v}_slope" for v in VITALS]].to_numpy())
    drift = feats[[f"{v}_cusum" for v in VITALS]].to_numpy().max(axis=1)
    activity = feats["steps10"].to_numpy()
    artifact = feats["artifact_suspect"].to_numpy()
    quality = feats["missing30"].to_numpy()
    asleep = feats["asleep"].to_numpy()
    triggers = feats["trigger"].to_numpy()
    systems = (dz[:, :3] > 2).sum(axis=1) + (dz[:, 3:] > 2).any(axis=1)
    profile_values = np.tile([(profile.age - 55) / 30, *(float(profile.has(k)) for k in PROFILE_FLAGS)],
                             (len(feats), 1))
    core = np.column_stack((np.clip(dz, 0, 12) / 4, np.clip(slope, -5, 5) / 3,
                            np.minimum(mins, 240) / 120, np.minimum(drift, 50) / 40,
                            np.minimum(activity, 160) / 80, artifact, quality, asleep, systems / 3,
                            triggers, profile_values))
    hinges = [severity > 3, severity > 6, severity > 10, mins > 25, mins > 90, activity > 35,
              activity > 75, quality > 0.2, quality > 0.6, (activity > 35) & (severity > 4),
              (mins > 25) & (activity < 35), artifact & (mins < 20)]
    return np.column_stack((core, *hinges)).astype(np.float32)


def _patient_history(feats, observed, baseline, profile):
    expected = feats[[f"{v}_exp" for v in VITALS]].to_numpy()
    sigma = np.array([baseline.models[v].sigma for v in VITALS])
    signed = (feats[[f"{v}_smooth" for v in VITALS]].to_numpy() - expected) / sigma
    columns = []
    nan_fraction = observed[VITALS].isna().rolling(35, min_periods=1).mean().to_numpy()
    sampling = np.array([1, 1, 0.2, 1 / 15, 1 / 15])
    loss = np.clip((nan_fraction - (1 - sampling)) / sampling, 0, 1)
    for i, vital in enumerate(VITALS):
        series = feats[f"{vital}_z"].clip(-10, 10)
        short = series.rolling(20, min_periods=5).mean()
        medium = series.rolling(75, min_periods=15).mean()
        long = series.rolling(240, min_periods=35).mean()
        columns.extend((np.clip(signed[:, i], -10, 10) / 4, short.fillna(0) / 4, medium.fillna(0) / 4,
                        long.fillna(0) / 4, (short - medium).fillna(0) / 4,
                        (medium - long).fillna(0) / 4, loss[:, i]))
    activity = feats["steps10"].to_numpy() / 80
    columns.extend((activity * np.nan_to_num(signed[:, 0]) / 4, activity * np.nan_to_num(signed[:, 1]) / 4,
                    feats["artifact_suspect"].to_numpy() * loss[:, :2].max(axis=1),
                    feats["asleep"].to_numpy() * np.nan_to_num(signed[:, 1]) / 4))
    record_defaults = {"hr": (72, 15), "spo2": (97, 5), "sbp": (122, 28), "dbp": (78, 18)}
    for v, (center, scale) in record_defaults.items():
        record = profile.history.get(v, {})
        columns.extend((np.full(len(feats), (record.get("median", center) - center) / scale),
                        np.full(len(feats), min(record.get("count", 0), 10) / 10)))
    return np.nan_to_num(np.column_stack(columns), nan=0.0).astype(np.float32), loss


@dataclass(frozen=True)
class PatientEvidence:
    patient_id: str
    features: np.ndarray
    trigger: np.ndarray
    candidates: np.ndarray
    safety: np.ndarray
    safety_reason: np.ndarray
    vitals: np.ndarray
    expected: np.ndarray
    context_features: np.ndarray
    coverage_loss: np.ndarray


@dataclass
class SyntheticPatient:
    profile: PatientProfile
    frame: object
    evidence: PatientEvidence
    events: list
    states: np.ndarray
    event_ids: np.ndarray
    checkin: np.ndarray
    recheck: np.ndarray
    fresh_values: np.ndarray
    review_draw: np.ndarray
    shifted: bool
    hypotheses: np.ndarray
    mode: str

    @classmethod
    def create(cls, profile, seed, forced, shifted=False, mode="standard"):
        engine = HealthStateEngine() if mode == "standard" else CompositeEngine(mode)
        sim = engine.simulate(profile, seed, forced=forced)
        rng = np.random.default_rng(seed + 479)
        observed = sim.frame[["t", *VITALS, "steps", "asleep"]].copy()
        if shifted:
            # Different recruitment, device noise and response behavior. The labels stay simulator-side.
            for vital, scale in zip(VITALS, (2.6, 0.75, 0.045, 3.5, 2.5)):
                observed[vital] += rng.normal(0, scale, len(observed))
            for start in rng.integers(EVAL_START, len(observed) - 15, size=8):
                observed.loc[start:start + 12, ["hr", "spo2"]] = np.nan
        baseline = fit_baseline(observed, profile, EVAL_START)
        feats = compute_features(observed, baseline, FeatureConfig())
        trigger = feats["trigger"].to_numpy()
        safety, reason = safety_flags(feats)
        context_features, loss = _patient_history(feats, observed, baseline, profile)
        evidence = PatientEvidence(
            profile.patient_id, _feature_matrix(feats, profile), trigger,
            np.flatnonzero(trigger & ~np.r_[False, trigger[:-1]]),
            np.flatnonzero(safety), reason,
            observed[VITALS].to_numpy(), feats[[f"{v}_exp" for v in VITALS]].to_numpy(),
            context_features, loss,
        )
        truth = sim.frame[[f"{v}_true" for v in VITALS]].to_numpy()
        sigma = np.array([baseline.models[v].sigma for v in VITALS])
        residual = truth - evidence.expected
        # Check-in replies depend on physiology and activity, with overlap, missing replies and noise.
        # The scenario kind and ground-truth event ID never generate the reply.
        strain = np.max(np.column_stack((np.abs(residual[:, 0]) / 24, -residual[:, 1] / 4,
                                         residual[:, 2] / 0.60, residual[:, 3] / 31,
                                         residual[:, 4] / 24)), axis=1)
        activity = feats["steps10"].to_numpy() / 90
        symptom = np.clip((0.02 + 0.33 * np.maximum(0, strain - 0.28) + 0.07 * activity)
                          * (0.63 if shifted else 1.0), 0.02, 0.76)
        context = np.clip(0.05 + 0.43 * activity + 0.18 * feats["artifact_suspect"].to_numpy(), 0, 0.64)
        nonresponse = (0.27 if shifted else 0.13) + 0.14 * feats["asleep"].to_numpy()
        draw = rng.random(len(feats))
        context_draw = rng.random(len(feats))
        checkin = np.where(draw < nonresponse, 0,
                           np.where(context_draw < symptom, 3,
                                    np.where(context_draw < symptom + context * (1 - symptom), 2, 1)))
        scales = np.array([RECHECK_NOISE[v] * (1.45 if shifted else 1) for v in VITALS])
        fresh = truth + rng.normal(size=truth.shape) * scales
        fresh[:, 1] = np.minimum(100.0, fresh[:, 1])
        z = (fresh - evidence.expected) / sigma
        fresh_max = np.max(np.column_stack([directional(v, z[:, i]) for i, v in enumerate(VITALS)]), axis=1)
        recheck = np.digitize(fresh_max, [2.7, 5.0])
        states = np.zeros(len(feats), dtype=np.int8)
        event_ids = np.zeros(len(feats), dtype=np.int16)
        hypotheses = np.zeros((len(feats), len(HYPOTHESES)), dtype=bool)
        for event in sim.events:
            end = event.end + event.offset
            state = EVENT_STATE[event.kind]
            if event.is_anomaly:
                states[event.start:end] = state
            else:
                region = states[event.start:end]
                region[region < RISK] = state
            kind = "sensor_problem" if event.kind in ("missing_data", "sensor_noise") else event.kind
            hypotheses[event.start:end, HYPOTHESES.index(kind)] = True
            if event.is_anomaly:
                event_ids[event.start:end + 60] = event.event_id
        return cls(profile, observed, evidence, sim.events, states, event_ids, checkin, recheck, fresh,
                   rng.random(len(feats)), shifted, hypotheses, mode)

    def alarm_windows(self):
        return {event.event_id: (event.start, min(event.end + event.offset + 60, len(self.event_ids)))
                for event in self.events if event.is_anomaly}

    def review_outcome(self, escalation_time):
        sensitivity = 0.88 if self.shifted else 0.95
        specificity = 0.89 if self.shifted else 0.96
        event_present = self.event_ids[escalation_time] != 0
        draw = self.review_draw[escalation_time]
        return bool(draw < (sensitivity if event_present else 1 - specificity))


def make_cohort(split, count, seed, shifted=False, mode="standard"):
    offsets = {"train": 13, "validation": 29, "test": 47, "shifted": 59, "demo": 73, "complex": 89, "novel": 113}
    offset = offsets[split]
    rng = np.random.default_rng([seed, offset])
    cohort = []
    for i in range(count):
        scenario = mode
        if mode == "mixed":
            scenario = "compound" if i % 5 < 3 else "standard"
        elif mode == "showcase":
            scenario = ("compound", "compound", "novel", "novel", "standard", "standard")[i % 6]
        observation_shift = shifted or scenario == "novel"
        patient = make_profile(f"{split}-{i + 1:03d}", rng, observation_shift)
        # Rotate all targeted anomalies while retaining a substantial negative cohort.
        forced = [ANOMALY_KINDS[(i // 2 + offset) % len(ANOMALY_KINDS)]] if i % 2 == 0 else []
        forced.extend(rng.choice(BENIGN_KINDS, size=int(rng.integers(0, 3)), replace=False).tolist())
        cohort.append(SyntheticPatient.create(patient, patient_seed(seed + offset, i), forced, observation_shift, scenario))
    return cohort
