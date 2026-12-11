from dataclasses import dataclass, field

import numpy as np

from .config import MINUTES_PER_DAY

BENIGN_KINDS = ["exercise", "sleep_deprivation", "sensor_noise", "missing_data"]
ANOMALY_KINDS = [
    "sudden_tachycardia",
    "acute_hypoxemia",
    "gradual_deterioration",
    "hypertensive_episode",
    "subtle_deviation",
]
BENIGN_WEIGHTS = {"exercise": 0.4, "sensor_noise": 0.25, "sleep_deprivation": 0.15, "missing_data": 0.2}
BENIGN_COUNT_PROBS = [0.2, 0.35, 0.3, 0.15]

EVENT_FAMILY = {
    "sudden_tachycardia": "sudden",
    "acute_hypoxemia": "sudden",
    "hypertensive_episode": "sudden",
    "gradual_deterioration": "gradual",
    "subtle_deviation": "personal",
    "exercise": "benign",
    "sleep_deprivation": "benign",
    "sensor_noise": "benign",
    "missing_data": "benign",
}

SYMPTOMS = {
    "sudden_tachycardia": [
        "My heart is racing and I feel lightheaded.",
        "Having palpitations, feel a bit dizzy.",
        "Chest feels fluttery and I'm short of breath.",
    ],
    "acute_hypoxemia": [
        "I'm short of breath.",
        "Struggling to catch my breath, coughing a lot.",
        "Breathing feels hard right now.",
    ],
    "gradual_deterioration": [
        "Feeling feverish and very tired.",
        "I have chills and feel weak.",
        "Feel unwell, achy and hot.",
    ],
    "hypertensive_episode": [
        "Bad headache and my vision is a bit blurry.",
        "Pounding headache since this afternoon.",
    ],
    "subtle_deviation": [
        "Feel more tired than usual and a bit lightheaded.",
        "Feeling weak and a little dizzy today.",
    ],
    "exercise": [
        "Just got back from a run.",
        "I was at the gym working out.",
        "Went for a long bike ride.",
    ],
    "sleep_deprivation": [
        "I barely slept last night.",
        "Only got about three hours of sleep, feeling wiped out.",
    ],
    "sensor_noise": [
        "The watch strap has been loose today.",
    ],
}
SYMPTOM_PROB = {
    "sudden_tachycardia": 0.8,
    "acute_hypoxemia": 0.75,
    "gradual_deterioration": 0.6,
    "hypertensive_episode": 0.5,
    "subtle_deviation": 0.4,
    "exercise": 0.9,
    "sleep_deprivation": 0.85,
    "sensor_noise": 0.5,
}
NEUTRAL_REPLIES = ["Feeling fine.", "All good, nothing unusual.", "A bit tired but okay.", "I feel okay."]
NO_RESPONSE = "No response from patient within 5 minutes."
NO_RESPONSE_PROB = 0.1


@dataclass
class Event:
    event_id: int
    kind: str
    start: int
    end: int
    is_anomaly: bool
    vital: str
    onset: int = 1
    offset: int = 1
    deltas: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    @property
    def family(self):
        return EVENT_FAMILY[self.kind]

    def envelope(self, n):
        t = np.arange(n, dtype=float)
        env = np.zeros(n)
        rise = np.clip((t - self.start) / max(self.onset, 1), 0, 1)
        fall = np.clip((self.end + self.offset - t) / max(self.offset, 1), 0, 1)
        active = (t >= self.start) & (t < self.end + self.offset)
        env[active] = np.minimum(rise, fall)[active]
        return env


def _hour(minute):
    return (minute % MINUTES_PER_DAY) / 60.0


def _free(intervals, start, end, buffer=90):
    return all(end + buffer <= s or start >= e + buffer for s, e in intervals)


def _place(rng, intervals, duration, lo, hi, condition=None, tries=200, allow_overrun=False):
    for _ in range(tries):
        latest = hi if allow_overrun else hi - duration
        if latest <= lo:
            return None
        start = int(rng.integers(lo, latest))
        end = start + duration
        if condition is not None and not condition(start, end):
            continue
        if _free(intervals, start, min(end, hi)):
            return start
    return None


def subtle_options(phys, rng):
    options = {}
    hr_room = 110 - (phys.hr_rest + phys.hr_circ_amp)
    if hr_room >= 14:
        options["hr"] = {"hr": float(min(rng.uniform(18, 28), hr_room))}
    temp_room = 37.85 - (phys.temp_base + phys.temp_amp)
    if temp_room >= 0.6:
        options["temp"] = {"temp": float(min(rng.uniform(0.8, 1.0), temp_room)), "hr": 6.0}
    if phys.spo2_base >= 96.0:
        drop = min(rng.uniform(3.5, 5.0), phys.spo2_base - 91.5)
        if drop >= 3.0:
            options["spo2"] = {"spo2": float(-drop), "hr": 5.0}
    if phys.sbp_base + phys.bp_amp + 28 < 155:
        options["sbp"] = {"sbp": float(rng.uniform(24, 30)), "dbp": float(rng.uniform(10, 14))}
    return options


def make_anomaly(kind, phys, rng, intervals, n, eval_start, event_id):
    if kind == "sudden_tachycardia":
        target = rng.uniform(135, 170)
        duration = int(rng.integers(20, 91))
        start = _place(rng, intervals, duration, eval_start + 60, n - 60)
        if start is None:
            return None
        return Event(
            event_id, kind, start, start + duration, True, "hr",
            onset=int(rng.integers(1, 3)), offset=2,
            deltas={"hr": float(target - phys.hr_rest), "sbp": -10.0, "dbp": -5.0},
        )
    if kind == "acute_hypoxemia":
        duration = int(rng.integers(60, 181))
        start = _place(rng, intervals, duration, eval_start + 60, n - 60)
        if start is None:
            return None
        return Event(
            event_id, kind, start, start + duration, True, "spo2",
            onset=int(rng.integers(10, 21)), offset=30,
            deltas={"spo2": float(-rng.uniform(6, 10)), "hr": float(rng.uniform(12, 18))},
        )
    if kind == "gradual_deterioration":
        onset = int(rng.integers(6 * 60, 12 * 60 + 1))
        duration = onset + int(rng.integers(6 * 60, 10 * 60 + 1))
        start = _place(rng, intervals, onset + 120, eval_start + 60, n - onset - 120, allow_overrun=False)
        if start is None:
            return None
        return Event(
            event_id, kind, start, min(start + duration, n), True, "temp",
            onset=onset, offset=120,
            deltas={
                "hr": float(rng.uniform(25, 38)),
                "temp": float(rng.uniform(1.3, 2.0)),
                "sbp": float(-rng.uniform(12, 25)),
                "dbp": float(-rng.uniform(8, 12)),
                "spo2": float(-rng.uniform(2, 4)),
            },
        )
    if kind == "hypertensive_episode":
        duration = int(rng.integers(120, 241))
        start = _place(rng, intervals, duration, eval_start + 60, n - 60)
        if start is None:
            return None
        return Event(
            event_id, kind, start, start + duration, True, "sbp",
            onset=int(rng.integers(20, 41)), offset=30,
            deltas={"sbp": float(rng.uniform(40, 60)), "dbp": float(rng.uniform(18, 25)), "hr": 5.0},
        )
    if kind == "subtle_deviation":
        options = subtle_options(phys, rng)
        if not options:
            return None
        vital = list(options)[int(rng.integers(len(options)))]
        duration = int(rng.integers(360, 961))
        start = _place(rng, intervals, duration, eval_start + 60, n - 120, allow_overrun=True)
        if start is None:
            return None
        return Event(
            event_id, kind, start, min(start + duration, n), True, vital,
            onset=int(rng.integers(30, 61)), offset=60, deltas=options[vital],
        )
    raise ValueError(kind)


def make_benign(kind, phys, rng, intervals, n, eval_start, event_id):
    if kind == "exercise":
        duration = int(rng.integers(30, 76))
        gain = 0.6 if phys.beta_blocker else 1.0
        start = _place(
            rng, intervals, duration, eval_start, n - 30,
            condition=lambda s, e: 7.0 <= _hour(s) <= 20.0,
        )
        if start is None:
            return None
        return Event(
            event_id, kind, start, start + duration, False, "hr", onset=3, offset=10,
            deltas={
                "hr": float(rng.uniform(15, 25) * gain),
                "sbp": float(rng.uniform(20, 30)),
                "dbp": 3.0,
                "temp": 0.4,
                "spo2": -0.5,
            },
            params={"cadence": float(rng.uniform(140, 170))},
        )
    if kind == "sleep_deprivation":
        days = n // MINUTES_PER_DAY
        nights = [d for d in range(2, days) if (d * MINUTES_PER_DAY) + 6 * 60 < n] or [1]
        if not nights:
            return None
        night = nights[int(rng.integers(len(nights)))]
        start = int((night - 1) * MINUTES_PER_DAY + phys.bedtime * 60)
        start = max(start, eval_start)
        end = min(start + 20 * 60, n)
        if not _free(intervals, start, end):
            return None
        wake_minute = night * MINUTES_PER_DAY + int(phys.wake * 60)
        return Event(
            event_id, kind, start, end, False, "hr", onset=120, offset=120,
            deltas={"hr": float(rng.uniform(6, 10)), "sbp": float(rng.uniform(5, 8)), "dbp": 3.0, "temp": 0.1},
            params={"sleep_start": int(wake_minute - 180), "wake_minute": int(wake_minute)},
        )
    if kind == "sensor_noise":
        duration = int(rng.integers(120, 361))
        start = _place(rng, intervals, duration, eval_start, n - 10)
        if start is None:
            return None
        artifacts = []
        t = start + int(rng.integers(5, 20))
        while t < start + duration:
            length = int(rng.integers(1, 5))
            vital = "hr" if rng.random() < 0.6 else "spo2"
            if vital == "hr":
                value = float(rng.uniform(150, 190) if rng.random() < 0.7 else rng.uniform(32, 42))
            else:
                value = float(rng.uniform(72, 86))
            artifacts.append((int(t), length, vital, value))
            t += length + int(rng.integers(10, 31))
        return Event(event_id, kind, start, start + duration, False, "hr", params={"artifacts": artifacts})
    if kind == "missing_data":
        duration = int(rng.integers(60, 241))
        start = _place(rng, intervals, duration, eval_start, n - 10)
        if start is None:
            return None
        return Event(event_id, kind, start, start + duration, False, "hr")
    raise ValueError(kind)


def schedule_events(phys, rng, n, eval_start, anomaly_prob=0.5, forced=None):
    intervals = []
    events = []
    if forced is not None:
        kinds = list(forced)
    else:
        kinds = []
        if rng.random() < anomaly_prob:
            kinds.append(ANOMALY_KINDS[int(rng.integers(len(ANOMALY_KINDS)))])
        count = int(rng.choice(len(BENIGN_COUNT_PROBS), p=BENIGN_COUNT_PROBS))
        names = list(BENIGN_WEIGHTS)
        weights = np.array([BENIGN_WEIGHTS[k] for k in names])
        kinds += [str(k) for k in rng.choice(names, size=count, p=weights / weights.sum())]
    ordered = [k for k in kinds if k in ANOMALY_KINDS] + [k for k in kinds if k == "sleep_deprivation"]
    ordered += [k for k in kinds if k in BENIGN_KINDS and k != "sleep_deprivation"]
    for kind in ordered:
        event_id = len(events) + 1
        if kind in ANOMALY_KINDS:
            event = make_anomaly(kind, phys, rng, intervals, n, eval_start, event_id)
            if event is None and forced is None:
                alternatives = [k for k in ANOMALY_KINDS if k != kind and k != "subtle_deviation"]
                event = make_anomaly(alternatives[int(rng.integers(len(alternatives)))], phys, rng, intervals, n, eval_start, event_id)
        else:
            event = make_benign(kind, phys, rng, intervals, n, eval_start, event_id)
        if event is not None:
            events.append(event)
            intervals.append((event.start, event.end + event.offset))
    return sorted(events, key=lambda e: e.start)
