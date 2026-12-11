from dataclasses import dataclass

import numpy as np

BASE_RULES = [
    ("hr", ">", 120.0, 10.0),
    ("hr", "<", 50.0, -5.0),
    ("spo2", "<", 90.0, -2.0),
    ("temp", ">", 38.0, 0.3),
    ("sbp", ">", 160.0, 10.0),
    ("sbp", "<", 90.0, -5.0),
    ("dbp", ">", 100.0, 5.0),
]
PERSISTENCE = {"hr": 2, "spo2": 2, "temp": 1, "sbp": 1, "dbp": 1}


def run_lengths(hit):
    hit = np.asarray(hit, dtype=bool)
    counts = np.cumsum(hit)
    reset = np.maximum.accumulate(np.where(~hit, counts, 0))
    return counts - reset


@dataclass
class ThresholdConfig:
    strictness: float = 0.0
    persistence_scale: int = 1
    cooldown: int = 30

    def rules(self):
        return [(v, op, limit + step * self.strictness) for v, op, limit, step in BASE_RULES]


class ThresholdMonitor:
    name = "threshold"

    def __init__(self, config=None):
        self.config = config or ThresholdConfig()

    def crossings(self, frame):
        events = []
        for vital, op, limit in self.config.rules():
            series = frame[vital].to_numpy()
            idx = np.nonzero(~np.isnan(series))[0]
            if len(idx) == 0:
                continue
            values = series[idx]
            hit = values > limit if op == ">" else values < limit
            need = PERSISTENCE[vital] * self.config.persistence_scale
            run = run_lengths(hit)
            for i in np.nonzero(run >= need)[0]:
                events.append((int(idx[i]), vital, float(values[i]), op, limit))
        events.sort()
        return events

    def run(self, frame, patient_id, start=0):
        alarms = []
        next_allowed = start
        for t, vital, value, op, limit in self.crossings(frame):
            if t < next_allowed:
                continue
            reason = f"{vital} {value:g} {op} {limit:g}"
            alarms.append({"patient_id": patient_id, "t": t, "source": "threshold", "reason": reason})
            next_allowed = t + self.config.cooldown
        return alarms
