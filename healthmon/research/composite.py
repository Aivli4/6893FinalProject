"""Independent physiological and sensor disturbances for compound cohorts."""

from dataclasses import dataclass, replace

import numpy as np

from ..config import EVAL_START
from ..scenarios import ANOMALY_KINDS, Event, make_anomaly, make_benign, schedule_events
from ..simulator import HealthStateEngine, Physiology, SimulationResult


@dataclass
class VariableCourse(Event):
    """An evaluation-only waveform with a temporary remission and delayed rebound."""

    def envelope(self, n):
        envelope = super().envelope(n)
        phase = np.clip((np.arange(n) - self.start) / max(1, self.end - self.start), 0, 1)
        remission = 1 - 0.68 * np.exp(-((phase - 0.42) / 0.16) ** 2)
        rebound = 0.85 + 0.15 * phase + 0.13 * np.sin(phase * np.pi * 7)
        return np.clip(envelope * remission * rebound, 0, 1)


def _relocate(event, start, n, delta_scale=1.0):
    shift = start - event.start
    params = event.params.copy()
    if "artifacts" in params:
        params["artifacts"] = [(s + shift, length, vital, value)
                               for s, length, vital, value in params["artifacts"]
                               if s + shift < n]
    return replace(event, start=start, end=min(n, event.end + shift), params=params,
                   deltas={name: delta * delta_scale for name, delta in event.deltas.items()})


class CompositeEngine(HealthStateEngine):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def _sleep_mask(self, phys, events, t):
        asleep = super()._sleep_mask(phys, events, t)
        for event in events:
            if event.kind == "exercise":
                asleep[event.start:event.end] = False
        return asleep

    def simulate(self, profile, seed, forced=None):
        rng = np.random.default_rng(seed)
        phys = Physiology.from_profile(profile, rng)
        events = schedule_events(phys, rng, self.n, self.eval_start, forced=forced)
        primary = next((event for event in events if event.is_anomaly), None)
        sequence = len(events) + 1
        if primary and rng.random() < 0.42:
            alternatives = [kind for kind in ANOMALY_KINDS if kind not in (primary.kind, "gradual_deterioration")]
            secondary = make_anomaly(str(rng.choice(alternatives)), phys, rng, [], self.n, EVAL_START, sequence)
            if secondary is not None:
                # Short episodes start close together; longer ones can acquire a second signal later.
                lead = min(primary.onset + int(rng.integers(12, 66)), (primary.end - primary.start) // 2)
                if primary.kind != "subtle_deviation":
                    events.append(_relocate(secondary, primary.start + lead, self.n, 0.82))
                    sequence += 1
        anchor = primary.start if primary else int(rng.integers(EVAL_START + 100, self.n - 340))
        for i, kind in enumerate(rng.choice(["exercise", "sensor_noise", "missing_data"], size=2, replace=False)):
            event = make_benign(str(kind), phys, rng, [], self.n, EVAL_START, sequence)
            if event is not None:
                overlap_start = anchor + int(rng.integers(-20, 16)) + i * 15
                events.append(_relocate(event, int(np.clip(overlap_start, EVAL_START + 5, self.n - 30)), self.n))
                sequence += 1
        if self.mode == "novel":
            events = [VariableCourse(**vars(replace(e, deltas={v: d * float(rng.uniform(0.68, 1.06))
                                                                for v, d in e.deltas.items()})))
                      if e.is_anomaly else e for e in events]
        events.sort(key=lambda event: (event.start, event.event_id))
        frame = self._generate(phys, events, rng)
        frame.insert(0, "patient_id", profile.patient_id)
        return SimulationResult(profile.patient_id, seed, phys, events, frame)
