from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import MINUTES_PER_DAY, VITALS
from .threshold import run_lengths

POP_MEAN = {"hr": 75.0, "spo2": 97.0, "temp": 36.7, "sbp": 122.0, "dbp": 78.0}
POP_SD_BETWEEN = {"hr": 10.0, "spo2": 1.5, "temp": 0.3, "sbp": 14.0, "dbp": 9.0}
POP_SD_WITHIN = {"hr": 6.0, "spo2": 1.0, "temp": 0.22, "sbp": 9.0, "dbp": 6.0}
SIGMA_FLOOR = {"hr": 3.0, "spo2": 0.8, "temp": 0.12, "sbp": 5.0, "dbp": 4.0}
SAMPLE_INTERVAL = {"hr": 1, "spo2": 1, "temp": 5, "sbp": 15, "dbp": 15}
MIN_SHAPE_HOURS = 20
MIN_LEVEL_HOURS = 1
AUTOCORR_MINUTES = 30
DIRECTION = {"hr": "both", "spo2": "low", "temp": "high", "sbp": "both", "dbp": "high"}


def _shape(amp, peak):
    angle = 2 * np.pi * peak / 24.0
    return amp * np.cos(angle), amp * np.sin(angle)


DEFAULT_SHAPE = {
    "hr": (*_shape(6.0, 16), 0.2, -6.0),
    "spo2": (0.0, 0.0, 0.0, -0.5),
    "temp": (*_shape(0.27, 18), 0.002, 0.0),
    "sbp": (*_shape(6.0, 14), 0.09, -9.0),
    "dbp": (*_shape(3.6, 14), 0.054, -5.4),
}


@dataclass
class VitalModel:
    intercept: float
    coefs: tuple
    sigma: float
    prior_mean: float
    n_samples: int
    personal_fit: bool

    def expected(self, cos_h, sin_h, steps_eff, asleep):
        b, c, d, e = self.coefs
        return self.intercept + b * cos_h + c * sin_h + d * steps_eff + e * asleep


@dataclass
class PersonalBaseline:
    models: dict = field(default_factory=dict)
    warmup_hours: float = 24.0
    use_history: bool = True
    personalized: bool = True

    def describe(self, vital, hour=None):
        m = self.models[vital]
        source = "personal fit" if m.personal_fit else "prior only"
        return f"{vital}: level {m.intercept:.2f}, sigma {m.sigma:.2f} ({source}, n={m.n_samples})"


def history_prior(profile, vital, use_history):
    if not use_history or profile is None:
        return POP_MEAN[vital], POP_SD_BETWEEN[vital], POP_SD_WITHIN[vital]
    f = profile.has
    within = POP_SD_WITHIN[vital]
    if vital == "hr":
        hist = profile.history_value("hr")
        mean = float(np.clip(hist, 55, 100)) if hist else 75.0
        mean -= 8.0 * f("beta_blocker")
        if f("afib"):
            within *= 2.0
        return mean, 7.0, within
    if vital in ("sbp", "dbp"):
        hist = profile.history_value(vital)
        if hist:
            return float(hist), 8.0 if vital == "sbp" else 6.0, within
        base = 122.0 + 12.0 * f("hypertension") if vital == "sbp" else 78.0 + 6.0 * f("hypertension")
        return base, 10.0 if vital == "sbp" else 7.0, within
    if vital == "spo2":
        mean = 92.0 if f("copd") else 97.0
        mean -= 1.0 * f("heart_failure")
        return mean, 1.5 if f("copd") else 1.0, within * (1.5 if f("copd") or f("sleep_apnea") else 1.0)
    return 36.7, 0.25, within


def _design(frame):
    hour = (frame["t"].to_numpy() % MINUTES_PER_DAY) / 60.0
    angle = 2 * np.pi * hour / 24.0
    steps_eff = frame["steps"].fillna(0).ewm(span=6, adjust=False).mean().to_numpy()
    asleep = frame["asleep"].to_numpy().astype(float)
    return np.cos(angle), np.sin(angle), steps_eff, asleep


def fit_baseline(frame, profile, fit_end, warmup_hours=24.0, use_history=True, personalized=True):
    cos_h, sin_h, steps_eff, asleep = _design(frame)
    t = frame["t"].to_numpy()
    window = (t >= fit_end - warmup_hours * 60) & (t < fit_end)
    models = {}
    for vital in VITALS:
        prior_mean, prior_sd, within_sd = history_prior(profile, vital, use_history)
        shape = DEFAULT_SHAPE[vital]
        if not personalized:
            sigma = float(np.hypot(POP_SD_BETWEEN[vital], POP_SD_WITHIN[vital]))
            models[vital] = VitalModel(POP_MEAN[vital], shape, sigma, POP_MEAN[vital], 0, False)
            continue
        y = frame[vital].to_numpy().astype(float)
        mask = window & ~np.isnan(y)
        n = int(mask.sum())
        shape_n = MIN_SHAPE_HOURS * 60 // SAMPLE_INTERVAL[vital]
        level_n = max(MIN_LEVEL_HOURS * 60 // SAMPLE_INTERVAL[vital], 3)
        coefs = shape
        sigma_w = within_sd
        level_hat = None
        if warmup_hours >= MIN_SHAPE_HOURS and n >= shape_n:
            X = np.column_stack([np.ones(n), cos_h[mask], sin_h[mask], steps_eff[mask], asleep[mask]])
            yy = y[mask]
            keep = np.ones(n, dtype=bool)
            beta = None
            for _ in range(2):
                beta, *_ = np.linalg.lstsq(X[keep], yy[keep], rcond=None)
                resid = yy - X @ beta
                mad = np.median(np.abs(resid[keep] - np.median(resid[keep]))) * 1.4826
                keep = np.abs(resid) <= 4 * max(mad, 1e-6)
            coefs = tuple(float(v) for v in beta[1:])
            level_hat = float(beta[0])
            sigma_w = max(float(mad), SIGMA_FLOOR[vital])
        elif n >= level_n:
            b, c, d, e = shape
            resid = y[mask] - (b * cos_h[mask] + c * sin_h[mask] + d * steps_eff[mask] + e * asleep[mask])
            level_hat = float(np.median(resid))
            mad = float(np.median(np.abs(resid - level_hat)) * 1.4826)
            sigma_w = max(mad, within_sd, SIGMA_FLOOR[vital])
        if level_hat is None:
            level = prior_mean
            post_var = prior_sd**2
        else:
            n_eff = max(n * SAMPLE_INTERVAL[vital] / AUTOCORR_MINUTES, 1.0)
            precision = 1.0 / prior_sd**2 + n_eff / sigma_w**2
            level = (prior_mean / prior_sd**2 + level_hat * n_eff / sigma_w**2) / precision
            post_var = 1.0 / precision
        sigma = float(max(np.sqrt(sigma_w**2 + post_var), SIGMA_FLOOR[vital]))
        models[vital] = VitalModel(float(level), coefs, sigma, float(prior_mean), n, coefs is not shape)
    return PersonalBaseline(models, warmup_hours, use_history, personalized)


def directional(vital, z):
    if DIRECTION[vital] == "both":
        return np.abs(z)
    if DIRECTION[vital] == "low":
        return -z
    return z


def _cusum(x, k, ceiling=np.inf, cap=6.0):
    out = np.empty(len(x))
    s = 0.0
    for i, v in enumerate(x):
        s = min(max(0.0, s + min(v, cap) - k), ceiling)
        out[i] = s
    return out


def _rolling_slope(values, window=120):
    s = pd.Series(values)
    t = pd.Series(np.arange(len(values), dtype=float))
    mean_t = t.rolling(window, min_periods=window // 2).mean()
    mean_x = s.rolling(window, min_periods=window // 2).mean()
    mean_tx = (s * t).rolling(window, min_periods=window // 2).mean()
    var_t = (t * t).rolling(window, min_periods=window // 2).mean() - mean_t**2
    return ((mean_tx - mean_t * mean_x) / var_t * 60.0).to_numpy()


@dataclass
class FeatureConfig:
    z_trigger: float = 3.0
    z_severe: float = 6.0
    persist_window: int = 15
    persist_fraction: float = 0.8
    cusum_k: float = 1.5
    cusum_h: float = 40.0
    use_trend: bool = True


def smooth_vitals(frame):
    out = {}
    for vital in ["hr", "spo2"]:
        out[vital] = frame[vital].rolling(5, min_periods=3).median().ffill(limit=5).to_numpy()
    temp = frame["temp"].dropna()
    out["temp"] = temp.rolling(3, min_periods=2).median().reindex(frame.index).ffill(limit=12).to_numpy()
    for vital in ["sbp", "dbp"]:
        out[vital] = frame[vital].ffill(limit=20).to_numpy()
    return out


def compute_features(frame, baseline, cfg):
    n = len(frame)
    cos_h, sin_h, steps_eff, asleep = _design(frame)
    smooth = smooth_vitals(frame)
    feats = {"t": frame["t"].to_numpy()}
    steps = frame["steps"]
    feats["steps10"] = steps.rolling(10, min_periods=1).mean().fillna(0).to_numpy()
    feats["steps30max"] = steps.rolling(30, min_periods=1).max().fillna(0).to_numpy()
    feats["missing30"] = frame["hr"].isna().astype(float).rolling(30, min_periods=1).mean().to_numpy()
    feats["asleep"] = asleep.astype(bool)
    trigger_any = np.zeros(n, dtype=bool)
    for vital in VITALS:
        model = baseline.models[vital]
        expected = model.expected(cos_h, sin_h, steps_eff, asleep)
        z = (smooth[vital] - expected) / model.sigma
        dz = directional(vital, z)
        dz_filled = np.nan_to_num(dz, nan=0.0)
        feats[f"{vital}_smooth"] = smooth[vital]
        feats[f"{vital}_exp"] = expected
        feats[f"{vital}_z"] = z
        feats[f"{vital}_dz"] = dz
        above = pd.Series(dz_filled > cfg.z_trigger, dtype=float)
        if vital in ("sbp", "dbp"):
            sampled = frame[vital].notna().to_numpy()
            sampled_dz = pd.Series(np.where(sampled, dz_filled, np.nan)).dropna()
            last_two = sampled_dz.rolling(2, min_periods=2).min().reindex(range(n)).ffill(limit=20).to_numpy()
            persist = np.nan_to_num(last_two, nan=0.0) > cfg.z_trigger
            severe = dz_filled > cfg.z_severe
        elif vital == "temp":
            persist = above.rolling(cfg.persist_window, min_periods=5).mean().fillna(0).to_numpy() >= cfg.persist_fraction
            severe = pd.Series(dz_filled > cfg.z_severe, dtype=float).rolling(10, min_periods=10).min().fillna(0).to_numpy() > 0
        else:
            persist = above.rolling(cfg.persist_window, min_periods=10).mean().fillna(0).to_numpy() >= cfg.persist_fraction
            severe = pd.Series(dz_filled > cfg.z_severe, dtype=float).rolling(3, min_periods=3).min().fillna(0).to_numpy() > 0
        z_filled = np.nan_to_num(z, nan=0.0)
        ceiling = cfg.cusum_h * 1.25
        if DIRECTION[vital] == "both":
            cusum = np.maximum(_cusum(z_filled, cfg.cusum_k, ceiling), _cusum(-z_filled, cfg.cusum_k, ceiling))
        else:
            cusum = _cusum(dz_filled, cfg.cusum_k, ceiling)
        drift = (cusum > cfg.cusum_h) if cfg.use_trend else np.zeros(n, dtype=bool)
        feats[f"{vital}_persist"] = persist
        feats[f"{vital}_severe"] = severe
        feats[f"{vital}_cusum"] = cusum
        feats[f"{vital}_drift"] = drift
        feats[f"{vital}_dev_min"] = run_lengths(dz_filled > 2.0)
        feats[f"{vital}_slope"] = _rolling_slope(pd.Series(smooth[vital]).ffill().to_numpy()) / model.sigma
        trig = persist | severe | drift
        feats[f"{vital}_trigger"] = trig
        trigger_any |= trig
    for vital in ["hr", "spo2"]:
        raw = frame[vital].to_numpy().astype(float)
        model = baseline.models[vital]
        raw_dz = directional(vital, (raw - feats[f"{vital}_exp"]) / model.sigma)
        gap = np.nan_to_num(raw_dz - feats[f"{vital}_dz"], nan=0.0)
        jump = np.abs(np.nan_to_num(np.diff(raw, prepend=raw[0]), nan=0.0)) > (25 if vital == "hr" else 6)
        spike = (gap > 4.0) | jump
        feats[f"{vital}_spike"] = pd.Series(spike.astype(float)).rolling(10, min_periods=1).max().to_numpy() > 0
        feats[f"{vital}_raw"] = raw
    feats["artifact_suspect"] = feats["hr_spike"] | feats["spo2_spike"]
    feats["trigger"] = trigger_any & (feats["missing30"] < 0.8)
    return pd.DataFrame(feats)


SAFETY_RULES = [
    ("spo2", "<=", 85.0, 5, "SpO2 <= 85% for 5 min"),
    ("hr", ">=", 150.0, 5, "HR >= 150 bpm at rest for 5 min"),
    ("hr", "<=", 38.0, 8, "HR <= 38 bpm for 8 min"),
    ("sbp", ">=", 200.0, 16, "SBP >= 200 mmHg on two readings"),
    ("sbp", "<=", 80.0, 16, "SBP <= 80 mmHg on two readings"),
    ("temp", ">=", 39.5, 5, "Temperature >= 39.5 °C"),
]


def safety_flags(feats):
    n = len(feats)
    flag = np.zeros(n, dtype=bool)
    reason = np.full(n, "", dtype=object)
    at_rest = feats["steps10"].to_numpy() < 40
    for vital, op, limit, minutes, label in SAFETY_RULES:
        values = feats[f"{vital}_smooth"].to_numpy()
        hit = np.nan_to_num(values >= limit if op == ">=" else values <= limit, nan=False).astype(bool)
        if vital == "hr" and op == ">=":
            hit &= at_rest
        sustained = run_lengths(hit) >= minutes
        new = sustained & ~flag
        reason[new] = label
        flag |= sustained
    return flag, reason
