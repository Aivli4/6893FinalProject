"""A learned state, transition and observation model for short-horizon planning."""

from dataclasses import dataclass

import numpy as np

from ..config import EVAL_START
from .data import CLINICAL_HYPOTHESES, HYPOTHESES, RISK, STATES
from .patient_model import PatientModel

WAIT, RECHECK, ASK, ESCALATE = range(4)
ACTIONS = ("MONITOR", "RECHECK", "INVESTIGATE", "ESCALATE")
DURATIONS = (15, 2, 5, 15)
HORIZONS = (2, 5, 15, 30, 60)
CASE_FEATURES = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24]


def probabilities(logits):
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def risk(belief):
    return float(belief[RISK:].sum())


def _fit_readings(x, target, seed):
    """Fit a regularized multinomial observation classifier with mini-batch Adam."""
    rng = np.random.default_rng(seed)
    x = np.column_stack((np.ones(len(x), dtype=np.float32), x))
    y = np.eye(len(STATES), dtype=np.float32)[target]
    w = np.zeros((x.shape[1], len(STATES)), dtype=np.float32)
    mean, variance = np.zeros_like(w), np.zeros_like(w)
    step = 0
    for _ in range(13):
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // 512)):
            step += 1
            xb = x[batch]
            gradient = xb.T @ (probabilities(xb @ w) - y[batch]) / len(batch)
            gradient[1:] += 0.0013 * w[1:]
            mean = 0.9 * mean + 0.1 * gradient
            variance = 0.999 * variance + 0.001 * gradient**2
            w -= (0.026 * mean / (1 - 0.9**step)) / (np.sqrt(variance / (1 - 0.999**step)) + 1e-7)
    return w


@dataclass(frozen=True)
class CaseBank:
    features: np.ndarray
    states: np.ndarray
    patient_ids: tuple
    minutes: np.ndarray
    background: np.ndarray | None = None

    @classmethod
    def fit(cls, patients, contextual=False):
        vectors, states, ids, minutes, background = [], [], [], [], []
        for patient in patients:
            e = patient.evidence
            # Archived snapshots come from completed simulation episodes only.
            # Include both benign and deteriorating outcomes and use at most one neighbor per patient.
            triggers = e.candidates[e.candidates >= EVAL_START][::2][:28]
            closed = [min(event.end - 1, event.start + max(20, (event.end - event.start) // 2))
                      for event in patient.events]
            times = sorted(set([*triggers, *closed, *range(EVAL_START + 60, len(e.trigger), 360)]))
            vectors.extend(e.features[times][:, CASE_FEATURES])
            states.extend(patient.states[times])
            ids.extend([e.patient_id] * len(times))
            minutes.extend(times)
            if contextual:
                background.extend(patient.hypotheses[times, CLINICAL_HYPOTHESES:])
        return cls(np.asarray(vectors, dtype=np.float32), np.asarray(states), tuple(ids), np.asarray(minutes),
                   np.asarray(background, dtype=np.float32) if contextual else None)

    def lookup(self, features, patient_id, allowed, background=None):
        delta = self.features - features[CASE_FEATURES]
        distances = np.einsum("ij,ij->i", delta, delta)
        if self.background is not None and background is not None:
            differences = self.background - background
            distances += 0.80 * np.einsum("ij,ij->i", differences, differences)
        if not len(allowed):
            return None, []
        count = min(40, len(allowed))
        nearest = allowed[np.argpartition(distances[allowed], count - 1)[:count]]
        seen, matches = {patient_id}, []
        weights = np.zeros(len(STATES), dtype=float)
        for k in nearest[np.argsort(distances[nearest], kind="stable")]:
            case_patient = self.patient_ids[k]
            if case_patient in seen or distances[k] > 4.5:
                continue
            seen.add(case_patient)
            similarity = float(np.exp(-distances[k] * 1.1))
            weights[self.states[k]] += similarity
            match = {"case": f"{case_patient}@{self.minutes[k]}", "outcome": STATES[self.states[k]],
                     "similarity": round(similarity, 3)}
            if self.background is not None:
                match["context"] = [name for name, flag in zip(HYPOTHESES[CLINICAL_HYPOTHESES:], self.background[k]) if flag]
            matches.append(match)
            if len(matches) == 5:
                break
        return (weights / weights.sum() if matches else None), matches


@dataclass(frozen=True)
class WorldModel:
    coefficients: np.ndarray
    prevalence: np.ndarray
    dynamics: dict
    responses: dict
    cases: CaseBank
    forecast_heads: dict
    forecast_weights: dict
    patient_model: PatientModel | None = None

    @classmethod
    def fit(cls, patients, seed, contextual=False):
        xs, ys = [], []
        ahead = {h: ([], []) for h in (15, 60)}
        dynamics = {h: np.full((len(STATES), len(STATES)), 0.25) for h in HORIZONS}
        responses = {RECHECK: np.full((len(STATES), 3), 0.75), ASK: np.full((len(STATES), 4), 0.75)}
        for patient in patients:
            times = np.arange(EVAL_START, len(patient.states), 5)
            xs.append(patient.evidence.features[times])
            ys.append(patient.states[times])
            np.add.at(responses[RECHECK], (patient.states[times], patient.recheck[times]), 1)
            np.add.at(responses[ASK], (patient.states[times], patient.checkin[times]), 1)
            for horizon in HORIZONS:
                idx = times[times + horizon < len(patient.states)]
                np.add.at(dynamics[horizon], (patient.states[idx], patient.states[idx + horizon]), 1)
                if horizon in ahead:
                    ahead[horizon][0].append(patient.evidence.features[idx])
                    ahead[horizon][1].append(patient.states[idx + horizon])
        target = np.concatenate(ys)
        heads = {h: _fit_readings(np.concatenate(x), np.concatenate(y), seed + h)
                 for h, (x, y) in ahead.items()}
        return cls(_fit_readings(np.concatenate(xs), target, seed),
                   normalize(np.bincount(target, minlength=len(STATES)) + 1.0),
                   {k: normalize(v) for k, v in dynamics.items()},
                   {k: normalize(v) for k, v in responses.items()}, CaseBank.fit(patients, contextual),
                   heads, {h: 0.75 for h in heads}, PatientModel.fit(patients, seed) if contextual else None)

    def predict_readings(self, features):
        return probabilities(features @ self.coefficients[1:] + self.coefficients[0])

    def forecast(self, belief, features, horizon):
        transition = belief @ self.dynamics[horizon]
        coef = self.forecast_heads[horizon]
        contextual = probabilities(features @ coef[1:] + coef[0])
        weight = self.forecast_weights[horizon]
        return (1 - weight) * transition + weight * contextual

    def update(self, reading, previous=None, minutes=0, response=None, similar=None):
        p = reading.astype(float, copy=True)
        if previous is not None and minutes > 0:
            h = min(HORIZONS, key=lambda value: abs(value - minutes))
            forecast = previous @ self.dynamics[h]
            # Overlapping wearable windows are correlated, so temper the carried-forward evidence.
            p *= np.clip(forecast / self.prevalence, 0.20, 9.0) ** 0.22
        if response is not None:
            action, outcome = response
            p *= self.responses[action][:, outcome] ** (0.60 if action == RECHECK else 0.88)
        p = normalize(p)
        return p if similar is None else p * 0.87 + similar * 0.13

    def plan(self, belief, features, repeat_penalty):
        p = risk(belief)

        def escalation(prob):
            return 5.4 * prob - 4.3 * (1 - prob) - repeat_penalty

        scores = np.array([0.0, 0.0, 0.0, escalation(p)])
        best_now = max(0.0, scores[ESCALATE])
        alternatives = {}
        for action in (RECHECK, ASK):
            forecast = belief @ self.dynamics[DURATIONS[action]]
            likelihood = self.responses[action]
            joint = forecast[:, None] * likelihood
            outcomes = joint.sum(axis=0)
            outcome_risk = joint[RISK:].sum(axis=0) / outcomes
            future_value = float(outcomes @ np.maximum(0.0, escalation(outcome_risk)))
            uncertainty_gain = max(0.0, risk(forecast) * (1 - risk(forecast)) -
                                   float(outcomes @ (outcome_risk * (1 - outcome_risk))))
            scores[action] = (future_value - best_now + 1.1 * uncertainty_gain -
                              (0.055 if action == RECHECK else 0.09) - 0.025 * DURATIONS[action] * p)
            alternatives[ACTIONS[action]] = [{"outcome": i, "probability": round(float(chance), 4),
                                              "deterioration_risk": round(float(outcome_risk[i]), 4)}
                                             for i, chance in enumerate(outcomes)]
        wait_risk = risk(self.forecast(belief, features, 15))
        scores[WAIT] = -0.22 * p - 0.20 * max(0.0, wait_risk - p)
        alternatives[ACTIONS[WAIT]] = {"risk_after_15_min": round(wait_risk, 4),
                                      "risk_after_60_min": round(risk(self.forecast(belief, features, 60)), 4)}
        alternatives[ACTIONS[ESCALATE]] = {"risk_now": round(p, 4), "simulated_review_minutes": 30}
        return scores, alternatives
