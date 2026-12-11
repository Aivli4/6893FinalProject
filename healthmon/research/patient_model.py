"""Factorized estimates of physiological and contextual explanations."""

from dataclasses import dataclass

import numpy as np

from ..config import EVAL_START, VITALS
from .data import CLINICAL_HYPOTHESES, HYPOTHESES

TARGETS = (*HYPOTHESES, "any_deterioration")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def feature_matrix(evidence):
    return np.column_stack((np.ones(len(evidence.features), dtype=np.float32),
                            evidence.features, evidence.context_features))


def labels(patient):
    y = patient.hypotheses
    return np.column_stack((y, y[:, :CLINICAL_HYPOTHESES].any(axis=1)))


def _fit(x, y, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((x.shape[1], y.shape[1]), dtype=np.float32)
    prevalence = np.clip(y.mean(axis=0), 1e-4, 1 - 1e-4)
    w[0] = np.log(prevalence / (1 - prevalence))
    momentum, squared = np.zeros_like(w), np.zeros_like(w)
    step = 0
    for _ in range(15):
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // 600)):
            step += 1
            xb = x[batch]
            grad = xb.T @ (sigmoid(xb @ w) - y[batch]) / len(batch)
            grad[1:] += 0.0008 * w[1:]
            momentum = 0.9 * momentum + 0.1 * grad
            squared = 0.999 * squared + 0.001 * grad**2
            w -= 0.024 * momentum / (1 - 0.9**step) / (np.sqrt(squared / (1 - 0.999**step)) + 1e-7)
    return w


@dataclass
class PatientModel:
    coefficients: np.ndarray
    response_ratios: dict
    weight: float = 0.60
    reference_coefficients: np.ndarray | None = None
    reference_weights: tuple = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def fit(cls, patients, seed):
        blocks = []
        counts = {1: np.full((2, len(TARGETS), 3), 1.5), 2: np.full((2, len(TARGETS), 4), 1.5)}
        for p in patients:
            times = np.arange(EVAL_START, len(p.states), 4)
            outcomes = labels(p)[times]
            blocks.append((feature_matrix(p.evidence)[times], outcomes))
            for action, observation in ((1, p.recheck), (2, p.checkin)):
                for i in range(len(TARGETS)):
                    np.add.at(counts[action][:, i, :], (outcomes[:, i].astype(int), observation[times]), 1)
        rng = np.random.default_rng(seed + 634)
        models = []
        for i in range(3):
            draw = rng.permutation(len(blocks))[:max(8, int(len(blocks) * 0.82))]
            x = np.concatenate([blocks[k][0] for k in draw])
            y = np.concatenate([blocks[k][1] for k in draw])
            models.append(_fit(x, y, seed + 171 * i))
        ratios = {}
        for action, count in counts.items():
            likelihood = count / count.sum(axis=-1, keepdims=True)
            ratios[action] = np.clip(likelihood[1] / likelihood[0], 0.15, 8)
        return cls(np.stack(models), ratios)

    def predict(self, evidence):
        x = feature_matrix(evidence)
        models = np.stack([sigmoid(x @ coef) for coef in self.coefficients])
        return models.mean(axis=0), models.std(axis=0)

    def reference_risk(self, observed):
        if self.reference_coefficients is None:
            return None
        coef = self.reference_coefficients
        logits = observed @ coef[1:] + coef[0]
        values = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return values[..., 4:].sum(axis=-1) / values.sum(axis=-1)

    def combine(self, original, posterior, reference, has_response=False):
        risk = (1 - self.weight) * original + self.weight * posterior[..., -1]
        if reference is None:
            return risk
        background = posterior[..., CLINICAL_HYPOTHESES:-1].max(axis=-1)
        weight = np.interp(background, (0.04, 0.24, 0.50, 0.80), self.reference_weights)
        if has_response:
            weight *= 0.52
        return (1 - weight) * risk + weight * reference

    def posterior(self, reading, response):
        if response is None:
            return reading.copy()
        action, outcome = response
        likelihood = self.response_ratios[action][:, outcome] ** (0.48 if action == 1 else 0.64)
        return (reading * likelihood) / (1 - reading + reading * likelihood)

    def calibrate(self, validation, readings):
        numerator = denominator = 0.0
        cached = []
        for patient, x in zip(validation, readings):
            base = x[EVAL_START::8, 4:].sum(axis=1)
            prediction, _ = self.predict(patient.evidence)
            target = labels(patient)[EVAL_START::8, -1]
            delta = prediction[EVAL_START::8, -1] - base
            numerator += float(delta @ (target - base))
            denominator += float(delta @ delta)
            cached.append((base, prediction[EVAL_START::8], target,
                           self.reference_risk(patient.evidence.features[EVAL_START::8])))
        self.weight = float(np.clip(numerator / max(denominator, 1e-10), 0.2, 0.88))
        if self.reference_coefficients is not None:
            bins_num = np.zeros(4)
            bins_den = np.zeros(4)
            for base, prediction, target, reference in cached:
                background = prediction[:, CLINICAL_HYPOTHESES:-1].max(axis=1)
                bin_idx = np.digitize(background, (0.14, 0.37, 0.65))
                inferred = self.combine(base, prediction, None)
                delta = reference - inferred
                np.add.at(bins_num, bin_idx, delta * (target - inferred))
                np.add.at(bins_den, bin_idx, delta**2)
            self.reference_weights = tuple(np.clip(bins_num / np.maximum(bins_den, 1e-10), 0.0, 0.83).tolist())

    def serializable(self):
        return {"coefficients": self.coefficients.tolist(), "weight": self.weight,
                "reference_coefficients": None if self.reference_coefficients is None else self.reference_coefficients.tolist(),
                "reference_weights": self.reference_weights,
                "response_ratios": {k: v.tolist() for k, v in self.response_ratios.items()}}

    @classmethod
    def restore(cls, body):
        reference = body.get("reference_coefficients")
        return cls(np.asarray(body["coefficients"], dtype=np.float32),
                   {int(k): np.asarray(v) for k, v in body["response_ratios"].items()}, body["weight"],
                   None if reference is None else np.asarray(reference, dtype=np.float32),
                   tuple(body.get("reference_weights", (0.0, 0.0, 0.0, 0.0))))


def explain_patient(evidence, minute, hypotheses, spread, combined_risk, disagreement):
    loss = evidence.coverage_loss[minute]
    ordered = np.argsort(hypotheses[:CLINICAL_HYPOTHESES])[::-1]
    context = np.max(hypotheses[CLINICAL_HYPOTHESES:-1])
    # These quantities are evidence-coverage and model-disagreement signals, not clinical confidence intervals.
    return {
        "hypotheses": {key: round(float(probability), 4) for key, probability in zip(TARGETS, hypotheses)},
        "ensemble_disagreement": round(float(spread[-1]), 4),
        "model_disagreement": round(float(disagreement), 4),
        "limited_channels": [vital for vital, value in zip(VITALS, loss) if value >= 0.56],
        "coexisting_context": bool(context >= 0.24 and combined_risk >= 0.22),
        "leading_hypothesis": HYPOTHESES[ordered[0]] if hypotheses[ordered[0]] >= 0.14 else None,
        "uncertain": bool(disagreement >= 0.18 or spread[-1] >= 0.11 or
                          (loss[:2].max() >= 0.62 and 0.09 < combined_risk < 0.86)),
    }
