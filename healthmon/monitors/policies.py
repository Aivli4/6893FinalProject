import re
from dataclasses import dataclass, field

from ..config import MINUTES_PER_DAY, VITAL_LABELS

ACTIONS = ["MONITOR", "RECHECK", "RETRIEVE", "INVESTIGATE", "ESCALATE"]
TERMINAL = {"MONITOR", "ESCALATE"}
EXPLANATIONS = [
    "activity",
    "benign_report",
    "artifact",
    "symptoms",
    "recurrent",
    "persistent",
    "multi_vital",
    "severe",
    "already_escalated",
    "unexplained",
    "other",
]
BENIGN_WORDS = ["run", "gym", "working out", "workout", "bike", "exercise", "walk", "slept", "sleep", "strap", "loose"]
SYMPTOM_WORDS = [
    "racing", "palpitation", "lightheaded", "dizzy", "short of breath", "breath", "chest", "fever", "chills",
    "weak", "headache", "vision", "achy", "hot", "unwell", "cough",
]


def classify_report(text):
    if text is None:
        return "none"
    lowered = text.lower()
    if "no response" in lowered:
        return "no_response"
    if any(re.search(r"\b" + re.escape(w), lowered) for w in SYMPTOM_WORDS):
        return "symptomatic"
    if any(re.search(r"\b" + re.escape(w), lowered) for w in BENIGN_WORDS):
        return "benign"
    return "neutral"


def systems(vitals):
    return {"bp" if v in ("sbp", "dbp") else v for v in vitals}


def clock(t):
    day = t // MINUTES_PER_DAY
    minute = t % MINUTES_PER_DAY
    return f"Day {day + 1} {minute // 60:02d}:{minute % 60:02d}"


@dataclass
class Decision:
    action: str
    rationale: str = ""
    watch_minutes: int = 30
    explanation: str = "other"
    source: str = "rule"


@dataclass
class Case:
    t: int
    patient_label: str
    observation: dict
    allowed_counts: dict
    steps: list = field(default_factory=list)

    def count(self, action):
        return sum(1 for s in self.steps if s["action"] == action)

    def allowed_actions(self):
        out = []
        for action in ACTIONS:
            limit = self.allowed_counts.get(action)
            if limit is None or self.count(action) < limit:
                out.append(action)
        return out

    def last_result(self, action):
        for step in reversed(self.steps):
            if step["action"] == action:
                return step
        return None

    def render(self):
        obs = self.observation
        lines = [
            f"Time: {clock(self.t)} ({'asleep' if obs['asleep'] else 'awake'}). Patient: {self.patient_label}.",
            f"Activity: mean {obs['steps10']:.0f} steps/min over last 10 min; max {obs['steps30max']:.0f} steps/min over last 30 min.",
            f"Data quality: {obs['missing30'] * 100:.0f}% of heart-rate samples missing in last 30 min; "
            f"artifact suspected: {'yes' if obs['artifact_suspect'] else 'no'}.",
            f"Triggered by: {', '.join(obs['reasons'])}.",
            "Vital signs (smoothed value | personal expected value now | z-score vs personal baseline | trend in SD/hour | minutes deviated > 2 SD | drift CUSUM):",
        ]
        for vital, v in obs["vitals"].items():
            flag = " <- triggered" if vital in obs["triggered"] else ""
            lines.append(
                f"  {VITAL_LABELS[vital]}: {v['value']} | {v['expected']} | z={v['z']:+.1f} | {v['trend']:+.2f} | {v['deviated_minutes']} | {v['cusum']:.0f}{flag}"
            )
        if self.steps:
            lines.append("")
            lines.append("Actions taken so far in this case:")
            for i, step in enumerate(self.steps, 1):
                lines.append(f"{i}. {step['action']} -> {step['result_text']}")
        return "\n".join(lines)


class RulePolicy:
    name = "rule"

    def __init__(self, z_trigger=3.0, z_severe=6.0, use_memory=True, use_active=True):
        self.z_trigger = z_trigger
        self.z_severe = z_severe
        self.use_memory = use_memory
        self.use_active = use_active

    def decide(self, case):
        obs = case.observation
        allowed = case.allowed_actions()
        triggered = obs["triggered"]
        severity = obs["severity"]
        at_rest = obs["steps10"] < 40 and obs["steps30max"] < 100
        cardio_only = set(triggered) <= {"hr", "sbp", "dbp", "temp"} and obs["vitals"]["temp"]["dz"] < 6

        if "RETRIEVE" in allowed and case.count("RETRIEVE") == 0:
            return Decision("RETRIEVE", "Load record, baseline and prior cases before deciding.")

        recheck = case.last_result("RECHECK")
        if recheck is not None:
            rechecked = recheck["result"]
            if rechecked and all(rechecked[v]["dz"] < self.z_trigger * 0.8 for v in rechecked):
                return Decision("MONITOR", "Re-measurement is back near baseline; likely artifact.", 15, "artifact")
            severity = max([severity] + [rechecked[v]["dz"] for v in rechecked])

        if self.use_active and obs["artifact_suspect"] and "RECHECK" in allowed and recheck is None:
            return Decision("RECHECK", "Signal shows spikes or jumps; confirm with a fresh measurement.")

        if severity >= self.z_severe and at_rest:
            if self.use_active and recheck is None and "RECHECK" in allowed:
                return Decision("RECHECK", "Large deviation at rest; confirm before escalating.")
            return Decision("ESCALATE", f"Confirmed severe deviation (z={severity:.1f}) at rest.", explanation="severe")

        if not at_rest and cardio_only and severity < 15:
            return Decision("MONITOR", "Deviation coincides with physical activity.", 20, "activity")

        prior = []
        retrieved = case.last_result("RETRIEVE")
        if self.use_memory and retrieved is not None:
            prior = [c for c in retrieved["result"].get("prior_cases", []) if set(c["vitals"]) & set(triggered)]
        recent_escalation = [c for c in prior if c["decision"] == "ESCALATE" and case.t - c["t_open"] <= 360]
        if recent_escalation and severity < max(c["severity"] for c in recent_escalation) + 2:
            return Decision("MONITOR", "Already escalated for this deviation; awaiting human review.", 120, "already_escalated")
        benign_prior = [c for c in prior if c["explanation"] in ("benign_report", "activity") and case.t - c["t_open"] <= 720]
        if benign_prior and severity < max(c["severity"] for c in benign_prior) + 2 and case.count("INVESTIGATE") == 0:
            return Decision("MONITOR", "Same deviation was recently explained by the patient.", 120, "benign_report")

        if self.use_active and "INVESTIGATE" in allowed and case.count("INVESTIGATE") == 0:
            return Decision("INVESTIGATE", "Ask the patient about symptoms and context.")

        report = classify_report(case.last_result("INVESTIGATE")["result_text"]) if case.count("INVESTIGATE") else "none"
        if report == "symptomatic":
            return Decision("ESCALATE", "Deviation with patient-reported symptoms.", explanation="symptoms")
        if report == "benign":
            if at_rest and (severity >= 8 or len(systems(triggered)) >= 3):
                return Decision("ESCALATE", "Deviation too large for the reported benign cause.", explanation="severe")
            return Decision("MONITOR", "Patient gave a benign explanation.", 60, "benign_report")
        if len(systems(triggered)) >= 2:
            return Decision("ESCALATE", "Unexplained deviation across multiple vitals.", explanation="multi_vital")
        longest = max(obs["vitals"][v]["deviated_minutes"] for v in triggered)
        unexplained_prior = [c for c in prior if c["decision"] == "MONITOR" and c["explanation"] == "unexplained" and case.t - c["t_open"] <= 180]
        if unexplained_prior and not obs["artifact_suspect"] and longest >= 30:
            return Decision("ESCALATE", "Recurrent unexplained deviation from personal baseline.", explanation="recurrent")
        if longest >= 60:
            return Decision("ESCALATE", f"Deviation persisting for {longest} minutes without explanation.", explanation="persistent")
        return Decision("MONITOR", "Unexplained but short-lived deviation; watch closely.", 30, "unexplained")
