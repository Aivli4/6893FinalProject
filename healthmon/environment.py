import numpy as np

from .scenarios import NEUTRAL_REPLIES, NO_RESPONSE, NO_RESPONSE_PROB, SYMPTOM_PROB, SYMPTOMS

RECHECK_NOISE = {"hr": 1.5, "spo2": 0.5, "temp": 0.05, "sbp": 3.0, "dbp": 2.0}
LATENCY = {"RECHECK": 2, "INVESTIGATE": 5, "RETRIEVE": 0, "MONITOR": 0, "ESCALATE": 0}


class PatientEnvironment:
    def __init__(self, frame, events, seed):
        self.frame = frame
        self.events = events
        self.seed = int(seed)
        self.n = len(frame)
        self._true = {v: frame[f"{v}_true"].to_numpy() for v in RECHECK_NOISE}

    def _rng(self, t, salt):
        return np.random.default_rng([self.seed, int(t), salt])

    def recheck(self, t, vitals):
        t = min(int(t), self.n - 1)
        rng = self._rng(t, 11)
        out = {}
        for vital in vitals:
            value = self._true[vital][t] + rng.normal(0, RECHECK_NOISE[vital])
            if vital == "spo2":
                value = min(value, 100.0)
            out[vital] = round(float(value), 2 if vital == "temp" else 0)
        return out

    def relevant_event(self, t):
        best = None
        for e in self.events:
            tail = 60 if e.kind == "exercise" else e.offset
            if e.start <= t < e.end + tail and e.kind in SYMPTOMS:
                if best is None or (e.is_anomaly and not best.is_anomaly):
                    best = e
        return best

    def investigate(self, t):
        t = min(int(t), self.n - 1)
        rng = self._rng(t, 23)
        if rng.random() < NO_RESPONSE_PROB:
            return NO_RESPONSE
        event = self.relevant_event(t)
        if event is not None:
            prob = SYMPTOM_PROB[event.kind]
            if event.kind == "gradual_deterioration":
                prob *= float(event.envelope(self.n)[t])
            if rng.random() < prob:
                options = SYMPTOMS[event.kind]
                return f"Patient reports: \"{options[int(rng.integers(len(options)))]}\""
        return f"Patient reports: \"{NEUTRAL_REPLIES[int(rng.integers(len(NEUTRAL_REPLIES)))]}\""
