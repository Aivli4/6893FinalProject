from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import DEFAULT_DAYS, EVAL_START, MINUTES_PER_DAY, START_TIME, VITALS
from .scenarios import schedule_events

TEMP_EVERY = 5
BP_EVERY = 15
DROPOUT_RATE = 0.005


@dataclass
class Physiology:
    hr_rest: float
    hr_circ_amp: float
    hr_sleep_drop: float
    hr_steps_coef: float
    hr_drift_sd: float
    hr_noise_sd: float
    spo2_base: float
    spo2_sleep_drop: float
    spo2_noise_sd: float
    apnea: bool
    temp_base: float
    temp_amp: float
    temp_noise_sd: float
    sbp_base: float
    dbp_base: float
    bp_amp: float
    bp_sleep_drop: float
    bp_steps_coef: float
    bp_noise_sd: float
    bedtime: float
    wake: float
    walk_bouts: float
    beta_blocker: bool

    @classmethod
    def from_profile(cls, profile, rng):
        f = profile.has
        hist_hr = profile.history_value("hr") or 75.0
        hr_rest = 0.5 * np.clip(hist_hr, 55, 100) + 0.5 * 70 + rng.normal(0, 5)
        hr_rest += -9 * f("beta_blocker") - 4 * f("rate_control") + 4 * f("obesity") + 4 * f("anemia") + 3 * f("heart_failure")
        hr_rest = float(np.clip(hr_rest, 50, 96))
        hist_sbp = profile.history_value("sbp")
        hist_dbp = profile.history_value("dbp")
        sbp = (hist_sbp if hist_sbp else 118 + 14 * f("hypertension")) - 4 + rng.normal(0, 5)
        dbp = (hist_dbp if hist_dbp else 76 + 8 * f("hypertension")) - 2 + rng.normal(0, 3)
        sbp = float(np.clip(sbp, 108, 162))
        dbp = float(np.clip(dbp, 62, 98))
        spo2 = 97.6 + rng.normal(0, 0.6)
        if f("copd"):
            spo2 = 92.0 + rng.normal(0, 1.2)
        spo2 -= 1.0 * f("heart_failure") + 0.4 * f("asthma")
        afib = f("afib")
        return cls(
            hr_rest=hr_rest,
            hr_circ_amp=float(rng.uniform(4, 8)),
            hr_sleep_drop=float(rng.uniform(4, 8)),
            hr_steps_coef=float(rng.uniform(0.17, 0.25) * (0.7 if f("beta_blocker") else 1.0)),
            hr_drift_sd=float(rng.uniform(2.0, 3.5) * (2.0 if afib else 1.0)),
            hr_noise_sd=float(rng.uniform(1.5, 2.5) * (3.0 if afib else 1.0)),
            spo2_base=float(np.clip(spo2, 88.5, 99.3)),
            spo2_sleep_drop=float(rng.uniform(0.3, 0.8) + 1.0 * f("copd")),
            spo2_noise_sd=float(rng.uniform(0.5, 0.9)),
            apnea=bool(f("sleep_apnea")),
            temp_base=float(36.6 + rng.normal(0, 0.18)),
            temp_amp=float(rng.uniform(0.2, 0.35)),
            temp_noise_sd=float(rng.uniform(0.05, 0.1)),
            sbp_base=sbp,
            dbp_base=dbp,
            bp_amp=float(rng.uniform(3, 5)),
            bp_sleep_drop=float(rng.uniform(4, 8)),
            bp_steps_coef=float(rng.uniform(0.06, 0.12)),
            bp_noise_sd=float(rng.uniform(3, 5)),
            bedtime=float(rng.uniform(21.8, 23.9)),
            wake=float(rng.uniform(6.0, 8.0)),
            walk_bouts=float(rng.uniform(4, 10)),
            beta_blocker=bool(f("beta_blocker")),
        )


def _ar1(rng, n, sd, tau):
    phi = np.exp(-1.0 / tau)
    noise = rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    # A one-pole filter with zero initial state, identical to the AR(1) recurrence.
    previous = 0.0
    values = np.empty_like(noise)
    for i, innovation in enumerate(noise):
        previous = innovation + phi * previous
        values[i] = previous
    return values


def _ewm(x, span):
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def patient_seed(base_seed, index):
    return int(base_seed) * 100003 + int(index) * 7919


@dataclass
class SimulationResult:
    patient_id: str
    seed: int
    physiology: Physiology
    events: list
    frame: pd.DataFrame

    def events_frame(self):
        import json

        rows = []
        for e in self.events:
            rows.append(
                {
                    "patient_id": self.patient_id,
                    "event_id": e.event_id,
                    "kind": e.kind,
                    "family": e.family,
                    "start": e.start,
                    "end": e.end,
                    "offset": e.offset,
                    "is_anomaly": int(e.is_anomaly),
                    "vital": e.vital,
                    "params": json.dumps({"deltas": e.deltas, "onset": e.onset, "offset": e.offset, **{k: v for k, v in e.params.items() if k != "artifacts"}}),
                }
            )
        return pd.DataFrame(rows, columns=["patient_id", "event_id", "kind", "family", "start", "end", "offset", "is_anomaly", "vital", "params"])


class HealthStateEngine:
    def __init__(self, days=DEFAULT_DAYS, eval_start=EVAL_START, anomaly_prob=0.5):
        self.days = days
        self.n = days * MINUTES_PER_DAY
        self.eval_start = eval_start
        self.anomaly_prob = anomaly_prob

    def simulate(self, profile, seed, forced=None):
        rng = np.random.default_rng(seed)
        phys = Physiology.from_profile(profile, rng)
        events = schedule_events(phys, rng, self.n, self.eval_start, self.anomaly_prob, forced=forced)
        frame = self._generate(phys, events, rng)
        frame.insert(0, "patient_id", profile.patient_id)
        return SimulationResult(profile.patient_id, seed, phys, events, frame)

    def _sleep_mask(self, phys, events, t):
        hour = (t % MINUTES_PER_DAY) / 60.0
        asleep = (hour >= phys.bedtime) | (hour < phys.wake)
        for e in events:
            if e.kind == "sleep_deprivation":
                bed = e.start
                asleep[(t >= bed) & (t < e.params["sleep_start"])] = False
        return asleep

    def _steps(self, phys, events, asleep, rng):
        n = self.n
        steps = np.where(asleep, 0.0, rng.poisson(3, n).astype(float))
        for day in range(self.days):
            bouts = rng.poisson(phys.walk_bouts)
            for _ in range(bouts):
                start = day * MINUTES_PER_DAY + int(rng.uniform(phys.wake + 0.5, phys.bedtime - 0.5) * 60)
                length = int(rng.integers(5, 26))
                cadence = rng.uniform(80, 115)
                sl = slice(start, min(start + length, n))
                steps[sl] = np.where(asleep[sl], 0.0, rng.normal(cadence, 8, len(steps[sl])))
        for e in events:
            if e.kind == "exercise":
                sl = slice(e.start, e.end)
                steps[sl] = rng.normal(e.params["cadence"], 6, e.end - e.start)
            if e.kind in ("sudden_tachycardia", "acute_hypoxemia", "hypertensive_episode"):
                sl = slice(e.start, e.end)
                steps[sl] = np.minimum(steps[sl], rng.poisson(2, e.end - e.start))
        return np.clip(steps, 0, 200)

    def _generate(self, phys, events, rng):
        n = self.n
        t = np.arange(n)
        hour = (t % MINUTES_PER_DAY) / 60.0
        asleep = self._sleep_mask(phys, events, t)
        steps = self._steps(phys, events, asleep, rng)
        steps_eff = _ewm(steps, 6)

        circ = lambda peak: np.cos(2 * np.pi * (hour - peak) / 24.0)
        hr = (
            phys.hr_rest
            + phys.hr_circ_amp * circ(16)
            - phys.hr_sleep_drop * asleep
            + phys.hr_steps_coef * steps_eff
            + _ar1(rng, n, phys.hr_drift_sd, 45)
        )
        spo2 = phys.spo2_base - phys.spo2_sleep_drop * asleep + _ar1(rng, n, 0.4, 30)
        if phys.apnea:
            dips = np.zeros(n)
            for start in np.nonzero(asleep & (rng.random(n) < 1 / 20))[0]:
                dips[start : start + int(rng.integers(1, 3))] -= rng.uniform(3, 6)
            spo2 += dips
        temp = phys.temp_base + phys.temp_amp * circ(18) + 0.002 * steps_eff + _ar1(rng, n, 0.06, 90)
        bp_common = phys.bp_amp * circ(14) - phys.bp_sleep_drop * asleep + phys.bp_steps_coef * steps_eff
        sbp = phys.sbp_base + bp_common + _ar1(rng, n, 3.0, 60)
        dbp = phys.dbp_base + 0.6 * bp_common + _ar1(rng, n, 2.0, 60)

        true = {"hr": hr, "spo2": spo2, "temp": temp, "sbp": sbp, "dbp": dbp}
        event_id = np.zeros(n, dtype=np.int16)
        for e in events:
            env = e.envelope(n)
            for vital, delta in e.deltas.items():
                true[vital] = true[vital] + delta * env
            event_id[(t >= e.start) & (t < e.end)] = e.event_id
        true["spo2"] = np.minimum(true["spo2"], 100.0)

        measured = {
            "hr": true["hr"] + rng.normal(0, phys.hr_noise_sd, n),
            "spo2": np.minimum(true["spo2"] + rng.normal(0, phys.spo2_noise_sd, n), 100.0),
            "temp": true["temp"] + rng.normal(0, phys.temp_noise_sd, n),
            "sbp": true["sbp"] + rng.normal(0, phys.bp_noise_sd, n),
            "dbp": true["dbp"] + rng.normal(0, phys.bp_noise_sd * 0.7, n),
        }
        measured["hr"] = np.round(measured["hr"])
        measured["spo2"] = np.round(measured["spo2"])
        measured["temp"] = np.round(measured["temp"], 2)
        measured["sbp"] = np.round(measured["sbp"])
        measured["dbp"] = np.round(measured["dbp"])
        temp_phase = int(rng.integers(TEMP_EVERY))
        bp_phase = int(rng.integers(BP_EVERY))
        measured["temp"][(t - temp_phase) % TEMP_EVERY != 0] = np.nan
        measured["sbp"][(t - bp_phase) % BP_EVERY != 0] = np.nan
        measured["dbp"][(t - bp_phase) % BP_EVERY != 0] = np.nan
        dropout = rng.random(n) < DROPOUT_RATE
        for vital in VITALS:
            measured[vital][dropout] = np.nan
        measured_steps = np.round(steps)

        for e in events:
            if e.kind == "sensor_noise":
                for start, length, vital, value in e.params["artifacts"]:
                    sl = slice(start, min(start + length, n))
                    measured[vital][sl] = np.round(value + rng.normal(0, 3, len(measured[vital][sl])))
            if e.kind == "missing_data":
                sl = slice(e.start, e.end)
                for vital in VITALS:
                    measured[vital][sl] = np.nan
                measured_steps[sl] = np.nan

        frame = pd.DataFrame({"t": t.astype(np.int32)})
        for vital in VITALS:
            frame[vital] = measured[vital].astype(np.float32)
        frame["steps"] = measured_steps.astype(np.float32)
        for vital in VITALS:
            frame[f"{vital}_true"] = true[vital].astype(np.float32)
        frame["asleep"] = asleep
        frame["event_id"] = event_id
        return frame


def timestamps(t):
    return pd.Timestamp(START_TIME) + pd.to_timedelta(np.asarray(t), unit="m")


def physiology_dict(phys):
    return asdict(phys)
