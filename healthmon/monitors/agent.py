from dataclasses import dataclass

import numpy as np

from ..config import EVAL_START, MINUTES_PER_DAY, VITALS
from ..db import AgentMemory
from ..environment import LATENCY
from .features import FeatureConfig, compute_features, directional, fit_baseline, safety_flags
from .policies import Case, Decision, RulePolicy, clock

MEMORY_WINDOW = 48 * 60


@dataclass
class AgentConfig:
    name: str = "agent"
    z_trigger: float = 3.0
    z_severe: float = 6.0
    persist_window: int = 15
    cusum_k: float = 1.5
    cusum_h: float = 40.0
    warmup_hours: float = 24.0
    use_history: bool = True
    personalized: bool = True
    use_trend: bool = True
    use_active: bool = True
    use_memory: bool = True
    use_safety: bool = True
    cooldown: int = 30
    max_steps: int = 6
    policy: str = "rule"

    def feature_config(self):
        return FeatureConfig(
            z_trigger=self.z_trigger,
            z_severe=self.z_severe,
            persist_window=self.persist_window,
            cusum_k=self.cusum_k,
            cusum_h=self.cusum_h,
            use_trend=self.use_trend,
        )

    def allowed_counts(self):
        counts = {"RETRIEVE": 1, "RECHECK": 2, "INVESTIGATE": 1}
        if not self.use_active:
            counts["RECHECK"] = 0
            counts["INVESTIGATE"] = 0
        return counts


def make_policy(config, llm_kwargs=None):
    rule = RulePolicy(config.z_trigger, config.z_severe, config.use_memory, config.use_active)
    if config.policy == "rule":
        return rule
    from .llm import ClaudePolicy

    return ClaudePolicy(fallback=rule, **(llm_kwargs or {}))


class AutonomousAgent:
    def __init__(self, config, policy, conn, run_id, system=None):
        self.config = config
        self.policy = policy
        self.conn = conn
        self.run_id = run_id
        self.system = system or config.name

    def prepare(self, frame, profile, eval_start=EVAL_START):
        baseline = fit_baseline(
            frame,
            profile,
            fit_end=eval_start,
            warmup_hours=self.config.warmup_hours,
            use_history=self.config.use_history,
            personalized=self.config.personalized,
        )
        feats = compute_features(frame, baseline, self.config.feature_config())
        return baseline, feats

    def observation(self, feats, t, triggered):
        row = feats.iloc[t]
        vitals = {}
        reasons = []
        for vital in VITALS:
            value = row[f"{vital}_smooth"]
            vitals[vital] = {
                "value": None if np.isnan(value) else round(float(value), 2 if vital == "temp" else 1),
                "expected": round(float(row[f"{vital}_exp"]), 2 if vital == "temp" else 1),
                "z": 0.0 if np.isnan(row[f"{vital}_z"]) else round(float(row[f"{vital}_z"]), 2),
                "dz": 0.0 if np.isnan(row[f"{vital}_dz"]) else round(float(row[f"{vital}_dz"]), 2),
                "trend": 0.0 if np.isnan(row[f"{vital}_slope"]) else round(float(row[f"{vital}_slope"]), 2),
                "deviated_minutes": int(row[f"{vital}_dev_min"]),
                "cusum": round(float(row[f"{vital}_cusum"]), 1),
            }
            if vital in triggered:
                kinds = [k for k in ("persist", "severe", "drift") if row[f"{vital}_{k}"]]
                label = {"persist": "persistent deviation", "severe": "large deviation", "drift": "cumulative drift"}
                reasons.append(f"{vital} " + " + ".join(label[k] for k in kinds))
        severity = max(vitals[v]["dz"] for v in triggered)
        return {
            "t": int(t),
            "asleep": bool(row["asleep"]),
            "steps10": float(row["steps10"]),
            "steps30max": float(row["steps30max"]),
            "missing30": float(row["missing30"]),
            "artifact_suspect": bool(row["artifact_suspect"]),
            "triggered": list(triggered),
            "severity": float(severity),
            "reasons": reasons,
            "vitals": vitals,
        }

    def _recheck(self, env, baseline, feats, t, vitals):
        values = env.recheck(t, vitals)
        row = feats.iloc[min(t, len(feats) - 1)]
        result = {}
        parts = []
        for vital, value in values.items():
            model = baseline.models[vital]
            z = (value - row[f"{vital}_exp"]) / model.sigma
            dz = float(directional(vital, np.array([z]))[0])
            result[vital] = {"value": value, "z": round(float(z), 2), "dz": round(dz, 2)}
            parts.append(f"{vital}={value} (z={z:+.1f})")
        return result, "Fresh measurement: " + ", ".join(parts)

    def _retrieve(self, memory, profile, baseline, feats, t):
        prior = memory.recent_cases(t, MEMORY_WINDOW) if self.config.use_memory else []
        lines = []
        if self.config.use_history and profile is not None:
            lines.append("Medical record: " + profile.summary().replace("\n", " "))
        else:
            lines.append("Medical record: not available to this agent.")
        base = []
        for vital in VITALS:
            m = baseline.models[vital]
            base.append(f"{vital} level {m.intercept:.1f} sd {m.sigma:.2f}")
        lines.append("Personal baseline (circadian/activity adjusted): " + "; ".join(base) + ".")
        hours = []
        for h in range(6, 0, -1):
            lo, hi = max(t - h * 60, 0), max(t - (h - 1) * 60, 1)
            chunk = feats.iloc[lo:hi]
            if chunk["hr_smooth"].notna().sum() == 0:
                hours.append(f"{clock(lo)[-5:]} no data")
                continue
            hours.append(
                f"{clock(lo)[-5:]} HR {chunk['hr_smooth'].mean():.0f}, SpO2 {chunk['spo2_smooth'].mean():.1f}, "
                f"T {chunk['temp_smooth'].mean():.2f}, SBP {chunk['sbp_smooth'].mean():.0f}, steps {chunk['steps10'].mean():.0f}/min"
            )
        lines.append("Last 6 hours (hourly means): " + " | ".join(hours) + ".")
        if self.config.use_memory:
            if prior:
                items = []
                for c in prior[-6:]:
                    ago = (t - c["t_open"]) / 60
                    items.append(
                        f"{clock(c['t_open'])} ({ago:.1f} h ago): {', '.join(c['vitals'])} deviation (max z {c['severity']:.1f}) -> "
                        f"{c['decision']} [{c['explanation']}]"
                    )
                lines.append("Memory of earlier cases: " + " ; ".join(items) + ".")
            else:
                lines.append("Memory of earlier cases: none in the last 48 hours.")
        return {"prior_cases": prior}, " ".join(lines)

    def run(self, frame, profile, env, patient_id, eval_start=EVAL_START, end=None):
        baseline, feats = self.prepare(frame, profile, eval_start)
        end = end if end is not None else len(frame)
        memory = AgentMemory(self.conn, self.run_id, self.system, patient_id)
        trigger = feats["trigger"].to_numpy()
        if self.config.use_safety:
            safety, safety_reason = safety_flags(feats)
        else:
            safety, safety_reason = np.zeros(len(feats), dtype=bool), None
        timeline = np.union1d(np.nonzero(trigger)[0], np.nonzero(safety)[0])
        timeline = timeline[(timeline >= eval_start) & (timeline < end)]
        trig_cols = {v: feats[f"{v}_trigger"].to_numpy() for v in VITALS}
        dz_cols = {v: np.nan_to_num(feats[f"{v}_dz"].to_numpy(), nan=0.0) for v in VITALS}
        alarms = []
        cases = []
        busy_until = eval_start
        alarm_block = eval_start
        watch = None
        label = profile.short_label() if (profile is not None and self.config.use_history) else "unknown history"
        if profile is not None:
            label = f"{profile.age}{profile.sex}; " + label.split(" · ", 1)[-1]
        for t in timeline:
            t = int(t)
            if safety[t] and t >= alarm_block:
                reason = safety_reason[t] or "safety rule"
                alarms.append({"patient_id": patient_id, "t": t, "source": "safety", "reason": reason})
                memory.record_case(
                    {
                        "t_open": t, "t_close": t, "vitals": [v for v in VITALS if trig_cols[v][t]] or ["hr"],
                        "severity": max(dz_cols[v][t] for v in VITALS), "decision": "ESCALATE",
                        "explanation": "severe", "steps": [{"action": "ESCALATE", "rationale": f"Safety rule: {reason}", "result_text": "", "source": "safety"}],
                    }
                )
                alarm_block = t + self.config.cooldown
                busy_until = max(busy_until, alarm_block)
                watch = None
                continue
            if not trigger[t]:
                continue
            triggered = [v for v in VITALS if trig_cols[v][t]]
            severity = max(dz_cols[v][t] for v in triggered)
            if t < busy_until:
                if watch is None or t < alarm_block:
                    continue
                worse = severity >= watch["severity"] + 2.0 or not set(triggered) <= set(watch["vitals"])
                if not worse:
                    continue
            case, decision, t_close = self._run_case(frame, feats, baseline, env, memory, profile, t, triggered, label)
            record = {
                "t_open": t, "t_close": t_close, "vitals": triggered, "severity": case.observation["severity"],
                "decision": decision.action, "watch_minutes": decision.watch_minutes if decision.action == "MONITOR" else 0,
                "explanation": decision.explanation, "steps": case.steps,
            }
            memory.record_case(record)
            cases.append(record)
            if decision.action == "ESCALATE":
                alarms.append({"patient_id": patient_id, "t": t_close, "source": "agent", "reason": decision.rationale})
                alarm_block = t_close + self.config.cooldown
                busy_until = alarm_block
                watch = {"severity": case.observation["severity"], "vitals": triggered}
            else:
                busy_until = t_close + decision.watch_minutes
                watch = {"severity": case.observation["severity"], "vitals": triggered}
        memory.commit()
        return alarms, cases, baseline, feats

    def _run_case(self, frame, feats, baseline, env, memory, profile, t, triggered, label):
        case = Case(t, label, self.observation(feats, t, triggered), self.config.allowed_counts())
        now = t
        decision = None
        for _ in range(self.config.max_steps):
            decision = self.policy.decide(case)
            if decision.action not in case.allowed_actions():
                decision = Decision("MONITOR", "Requested action unavailable; keep watching.", 30, "other")
            now += LATENCY[decision.action]
            step = {"action": decision.action, "rationale": decision.rationale, "source": decision.source, "t": int(now)}
            if decision.action == "RECHECK":
                step["result"], step["result_text"] = self._recheck(env, baseline, feats, now, triggered)
            elif decision.action == "INVESTIGATE":
                step["result"], step["result_text"] = None, env.investigate(now)
            elif decision.action == "RETRIEVE":
                step["result"], step["result_text"] = self._retrieve(memory, profile, baseline, feats, t)
            else:
                step["result"], step["result_text"] = None, ""
            case.steps.append(step)
            if decision.action in ("MONITOR", "ESCALATE"):
                break
        else:
            decision = Decision("MONITOR", "Step budget exhausted; keep watching.", 30, "other")
            case.steps.append({"action": "MONITOR", "rationale": decision.rationale, "source": "budget", "t": int(now), "result": None, "result_text": ""})
        for step in case.steps:
            if step["action"] == "RETRIEVE":
                step["result"] = {"prior_case_ids": [c["case_id"] for c in step["result"]["prior_cases"]]} if step["result"] else None
        return case, decision, int(now)
