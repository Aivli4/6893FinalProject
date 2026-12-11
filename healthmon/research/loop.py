"""Sequential observation, planning, action, simulated feedback and learning."""

from dataclasses import dataclass, field

import numpy as np

from ..config import EVAL_START, VITALS
from .data import CHECKIN_TEXT, CLINICAL_HYPOTHESES, RECHECK_TEXT, REVIEW_DELAY, STATES
from .patient_model import explain_patient
from .world import ACTIONS, ASK, DURATIONS, ESCALATE, RECHECK, WAIT, risk


def _score_risk(probability):
    return int(np.searchsorted([0.025, 0.09, 0.19, 0.32, 0.49, 0.67, 0.84, 0.95], probability))


@dataclass
class QPolicy:
    values: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    scale: float = 0.75
    escalation_bias: float = 0.0

    def correction(self, state):
        return self.scale * self.values.get(state, np.zeros(4))

    def scores(self, context):
        return context.scores + self.correction(context.state) + np.array([0, 0, 0, self.escalation_bias])

    def pick(self, context, rng=None, exploration=0.0):
        if rng is not None and rng.random() < exploration:
            return int(rng.choice(context.allowed))
        scores = self.scores(context)
        return int(context.allowed[np.argmax(scores[context.allowed])])

    def learn(self, current, action, reward, following, elapsed):
        q = self.values.setdefault(current.state, np.zeros(4))
        n = self.counts.setdefault(current.state, np.zeros(4, dtype=int))
        n[action] += 1
        future = 0.0 if following is None else float(np.max(self.scores(following)[following.allowed]))
        prior = current.scores[action]
        target = np.clip(reward + 0.87 ** (elapsed / 15) * future - prior, -3.5, 3.5)
        rate = 0.16 / (1 + 0.035 * (n[action] - 1)) ** 0.5
        q[action] += rate * (target - q[action])


@dataclass
class Context:
    belief: np.ndarray
    scores: np.ndarray
    state: tuple
    allowed: np.ndarray
    alternatives: dict
    cases: list
    assessment: dict | None
    watch_minutes: int


@dataclass
class RunResult:
    alarms: list = field(default_factory=list)
    reviews: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    queries: list = field(default_factory=lambda: [0, 0])
    total_reward: float = 0.0
    minutes_observed: int = 0


class AgentSession:
    """This side receives only visible evidence, performed action results and completed reviews."""

    def __init__(self, world, evidence, use_cases, readings=None, case_cache=None, context_readings=None):
        self.world = world
        self.evidence = evidence
        self.readings = world.predict_readings(evidence.features) if readings is None else readings
        self.use_cases = use_cases
        self.case_cache = {} if case_cache is None else case_cache
        self.neighbors = np.array([i for i, pid in enumerate(world.cases.patient_ids)
                                   if pid != evidence.patient_id], dtype=int)
        self.previous = None
        self.previous_time = EVAL_START
        self.last_query = {RECHECK: -10_000, ASK: -10_000}
        self.last_alarm = -10_000
        self.alarm_features = None
        self.last_low_risk = -10_000
        self.reviews = []
        self.patient_model = world.patient_model
        if context_readings is None and self.patient_model is not None:
            context_readings = (*self.patient_model.predict(evidence),
                                self.patient_model.reference_risk(evidence.features))
        self.context_readings = context_readings
        self.last_assessment = None
        self.alarm_assessment = None

    def mark_alert(self, t):
        self.last_alarm = t
        self.alarm_features = self.evidence.features[t, :5].copy()
        self.alarm_assessment = self.last_assessment

    def decision(self, t, response):
        similar, cases = None, []
        background = None if self.context_readings is None else self.context_readings[0][t, CLINICAL_HYPOTHESES:-1]
        if self.use_cases and (self.evidence.trigger[t] or risk(self.readings[t]) > 0.09
                               or (background is not None and background.max() >= 0.35)):
            if t not in self.case_cache:
                self.case_cache[t] = self.world.cases.lookup(self.evidence.features[t], self.evidence.patient_id,
                                                           self.neighbors, background)
            similar, cases = self.case_cache[t]
        belief = self.world.update(self.readings[t], self.previous, t - self.previous_time, response, similar)
        assessment = None
        if self.patient_model is not None:
            predictions, spread, reference = self.context_readings
            posterior = self.patient_model.posterior(predictions[t], response)
            original = risk(belief)
            p = self.patient_model.combine(original, posterior, None if reference is None else reference[t],
                                           has_response=response is not None)
            belief[:4] *= (1 - p) / max(1e-9, 1 - original)
            belief[4:] *= p / max(1e-9, original)
            assessment = explain_patient(self.evidence, t, posterior, spread[t], p, abs(original - posterior[-1]))
        self.last_assessment = assessment
        self.previous, self.previous_time = belief, t
        p = risk(belief)
        if p < 0.14:
            self.last_low_risk = t
        recent_review = self.reviews[-1] if self.reviews and self.reviews[-1]["alarm_minute"] == self.last_alarm else None
        confirmed = recent_review and recent_review["outcome"] == "concern_confirmed"
        same_episode = False
        if confirmed and t - self.last_alarm < 360 and self.last_low_risk <= self.last_alarm:
            current = self.evidence.features[t, :5]
            materially_worse = np.any((current > 1.5) & (current - self.alarm_features > 1.3))
            same_episode = not materially_worse
        repeat_penalty = 0.8 if recent_review and not confirmed and t - self.last_alarm < 180 else 0.0
        features = self.evidence.features[t]
        scores, alternatives = self.world.plan(belief, features, repeat_penalty)
        watch_minutes = DURATIONS[WAIT]
        uncertain = assessment is not None and assessment["uncertain"]
        if assessment is not None:
            rising = alternatives[ACTIONS[WAIT]]["risk_after_15_min"] - p
            if uncertain and 0.15 < p < 0.77:
                scores[RECHECK] += 0.11
                watch_minutes = 8
            if p >= 0.20 and rising >= 0.045:
                scores[WAIT] -= min(0.24, 1.6 * rising)
                watch_minutes = 8
            # A newly strong phenotype can justify reassessment during an open review episode.
            if same_episode and self.alarm_assessment is not None:
                lead = assessment["leading_hypothesis"]
                now = assessment["hypotheses"].get(lead, 0)
                then = self.alarm_assessment["hypotheses"].get(lead, 0)
                if now >= 0.67 and now - then >= 0.49:
                    same_episode = False
        allowed = [WAIT]
        candidate = self.evidence.trigger[t] or p >= 0.08
        if assessment is not None:
            candidate = p >= 0.11 or (self.evidence.trigger[t] and (p >= 0.055 or uncertain))
        if candidate and t - self.last_alarm >= 45:
            recheck_interval = 35 if assessment is not None and not uncertain else 25
            if t - self.last_query[RECHECK] >= recheck_interval:
                allowed.append(RECHECK)
            if t - self.last_query[ASK] >= 50:
                allowed.append(ASK)
        if (self.evidence.trigger[t] or p >= 0.23) and t - self.last_alarm >= 120 and not same_episode:
            allowed.append(ESCALATE)
        state = (_score_risk(p), int(belief[3] > 0.23 or features[13] != 0),
                 0 if response is None else 1 + response[0], int(t - self.last_alarm < 120),
                 int(repeat_penalty > 0), int(self.evidence.trigger[t]))
        return Context(belief, scores, state, np.asarray(allowed, dtype=int), alternatives, cases,
                       assessment, watch_minutes)


def run_patient(patient, world, policy, *, use_cases=True, train=False, rng=None, exploration=0.0,
                trace=False, readings=None, case_cache=None, context_readings=None):
    evidence = patient.evidence
    session = AgentSession(world, evidence, use_cases, readings, case_cache, context_readings)
    result = RunResult()
    notified = set()
    missed = set()
    intervals = patient.alarm_windows()
    pending_reviews = []
    end = len(evidence.trigger)
    t = EVAL_START
    last_safety = -10_000
    previous_transition = None
    response = None

    def notify(minute, source, reason):
        active = [eid for eid, (start, stop) in intervals.items() if start <= minute < stop]
        unseen = [eid for eid in active if eid not in notified]
        if unseen:
            notified.update(unseen)
            delay = min(minute - intervals[eid][0] for eid in unseen)
            reward = 5.1 - min(delay, 300) * 0.007
        else:
            reward = -0.95 if active else -4.1
        session.mark_alert(minute)
        result.alarms.append({"minute": minute, "source": source, "reason": reason,
                              "simulated_recommendation": "human_review",
                              "message": "Recommend human review of the change in vital signs and any recent recheck or check-in results."})
        pending_reviews.append((minute + REVIEW_DELAY, minute))
        return reward

    while t < end:
        while pending_reviews and pending_reviews[0][0] <= t:
            due, alarm_time = pending_reviews.pop(0)
            confirmed = patient.review_outcome(alarm_time)
            review = {"minute": due, "alarm_minute": alarm_time,
                      "outcome": "concern_confirmed" if confirmed else "concern_unconfirmed"}
            session.reviews.append(review)
            result.reviews.append(review)
        # The independent safety path interrupts observation waits and action latency.
        safety_index = int(np.searchsorted(evidence.safety, max(t, last_safety + 120)))
        safety_at = int(evidence.safety[safety_index]) if safety_index < len(evidence.safety) else end
        if safety_at == t:
            result.total_reward += notify(t, "safety", str(evidence.safety_reason[t]))
            last_safety = t
            safety_index = int(np.searchsorted(evidence.safety, t + 120))
            safety_at = int(evidence.safety[safety_index]) if safety_index < len(evidence.safety) else end
        ctx = session.decision(t, response)
        if train and previous_transition is not None:
            policy.learn(*previous_transition[:3], ctx, previous_transition[3])
        action = policy.pick(ctx, rng, exploration)
        reward = 0.0
        if action == ESCALATE:
            reward += notify(t, "policy", f"world model risk {risk(ctx.belief):.3f}")
        if action in (RECHECK, ASK):
            result.queries[action - 1] += 1
            session.last_query[action] = t
            reward -= 0.095 if action == RECHECK else 0.17
        due = t + (ctx.watch_minutes if action == WAIT else DURATIONS[action])
        next_t = min(due, end, safety_at)
        if action == WAIT:
            k = int(np.searchsorted(evidence.candidates, t + 3))
            if k < len(evidence.candidates):
                next_t = min(next_t, int(evidence.candidates[k]))
        if pending_reviews:
            next_t = min(next_t, pending_reviews[0][0])

        # A scheduled review can be delivered at the next decision without canceling an active query.
        if action in (RECHECK, ASK) and next_t < due and next_t != safety_at and next_t != end:
            next_t = min(due, end, safety_at)
        next_response = None
        response_detail = None
        if action in (RECHECK, ASK) and next_t == due and next_t < end and next_t != safety_at:
            outcomes = patient.recheck if action == RECHECK else patient.checkin
            value = int(outcomes[next_t])
            next_response = (action, value)
            response_detail = {"minute": next_t, "category": value,
                               "text": (RECHECK_TEXT if action == RECHECK else CHECKIN_TEXT)[value]}
            if action == RECHECK:
                response_detail["fresh_vitals"] = dict(zip(VITALS, np.round(patient.fresh_values[next_t], 2).tolist()))
        reward -= 0.006 * sum(max(0, min(next_t, stop) - max(t, start))
                              for eid, (start, stop) in intervals.items() if eid not in notified)
        for event_id, (_, deadline) in intervals.items():
            if next_t >= deadline and event_id not in notified and event_id not in missed:
                missed.add(event_id)
                reward -= 5.5
        result.total_reward += reward
        if trace:
            final_scores = policy.scores(ctx)
            result.trace.append({
                "minute": t, "next_minute": next_t, "action": ACTIONS[action],
                "risk": round(risk(ctx.belief), 5),
                "belief": {key: round(float(value), 5) for key, value in zip(STATES, ctx.belief)},
                "lookahead": ctx.alternatives, "similar_cases": ctx.cases,
                "patient_assessment": ctx.assessment,
                "scores": {ACTIONS[a]: round(float(final_scores[a]), 4) for a in ctx.allowed},
                "learned_adjustment": round(float(policy.correction(ctx.state)[action]), 4),
                "incoming_observation": response,
                "response": response_detail,
                "interrupted_by_safety": bool(action in (RECHECK, ASK) and next_t == safety_at and next_t < end),
                "wearable": {v: round(float(x), 2) if np.isfinite(x) else None
                             for v, x in zip(VITALS, evidence.vitals[t])},
                "expected_now": {v: round(float(x), 2) for v, x in zip(VITALS, evidence.expected[t])},
                "latest_review": session.reviews[-1] if session.reviews else None,
            })
        previous_transition = (ctx, action, reward, next_t - t)
        response, t = next_response, next_t
    if train and previous_transition is not None:
        policy.learn(*previous_transition[:3], None, previous_transition[3])
    result.minutes_observed = end - EVAL_START
    return result
