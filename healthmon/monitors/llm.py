import hashlib
import json
import sqlite3
import threading
import time
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from ..config import LLM_CACHE_PATH, llm_effort, llm_model, load_env
from .policies import Decision

SYSTEM_PROMPT = """You are the decision module of an autonomous remote health-monitoring agent in a research simulation. \
The agent watches a patient's wearable stream (heart rate, SpO2, temperature, blood pressure, step count) and has \
built a personal baseline for this patient from their medical record and recent data. A deterministic triage layer \
has opened a case because one or more vitals deviate from that personal baseline. Your job is to choose the next \
action for this case.

Actions:
- RETRIEVE: load the patient's medical record summary (conditions, medications, clinic vitals), their personal \
baseline, recent hourly vitals, and the agent's memory of earlier cases for this patient. Takes no time.
- RECHECK: request an immediate fresh measurement of the triggered vitals (takes about 2 minutes). Useful when the \
signal may be a sensor artifact (spikes, sudden jumps, loose strap).
- INVESTIGATE: send the patient a check-in message asking about symptoms and context (takes about 5 minutes; the \
patient may not answer).
- MONITOR: close the case and keep watching. Set watch_minutes (15-240) for how long similar deviations should be \
suppressed before a new case can open; a clearly worse deviation reopens a case earlier.
- ESCALATE: alert a human clinician to review this patient now.

Goals, in order: do not miss genuine deterioration (sustained or worsening unexplained deviations, symptoms, \
deviations across several vitals, large deviations at rest), keep false alarms low (physical activity, poor sleep, \
sensor artifacts, and deviations the patient explains benignly usually do not need a clinician), and escalate \
early rather than late when evidence of real deterioration is present. Judge deviations against this patient's own \
baseline and known conditions, not population norms. A deviation that keeps recurring without explanation is \
itself a reason to escalate. If memory shows you already escalated the same deviation recently and it has not \
clearly worsened, prefer MONITOR with a long watch instead of a duplicate alert.

You do not diagnose or treat; you only choose the monitoring action. Separate hard-coded safety rules already \
escalate life-threatening readings, so you will not see those. Choose only among the allowed actions listed in the \
case. Gather information when it would change your decision; act once you have enough. Keep the rationale to one or \
two sentences."""


class LLMDecision(BaseModel):
    action: Literal["MONITOR", "RECHECK", "RETRIEVE", "INVESTIGATE", "ESCALATE"]
    rationale: str
    watch_minutes: int = Field(description="Only used for MONITOR; 15-240.")
    explanation: Literal[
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


class LLMCache:
    def __init__(self, path=LLM_CACHE_PATH):
        self.path = str(path)
        self.lock = threading.Lock()
        conn = sqlite3.connect(self.path)
        conn.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, prompt TEXT, response TEXT, usage TEXT, created REAL)")
        conn.commit()
        conn.close()

    def get(self, key):
        with self.lock:
            conn = sqlite3.connect(self.path)
            row = conn.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
            conn.close()
        return json.loads(row[0]) if row else None

    def put(self, key, model, prompt, response, usage):
        with self.lock:
            conn = sqlite3.connect(self.path)
            conn.execute(
                "INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)",
                (key, model, prompt, json.dumps(response), json.dumps(usage), time.time()),
            )
            conn.commit()
            conn.close()

    def usage_summary(self, keys=None):
        conn = sqlite3.connect(self.path)
        rows = conn.execute("SELECT key, model, usage FROM calls").fetchall()
        conn.close()
        totals = {}
        for key, model, usage in rows:
            if keys is not None and key not in keys:
                continue
            u = json.loads(usage)
            t = totals.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            t["calls"] += 1
            t["input_tokens"] += u.get("input_tokens", 0)
            t["output_tokens"] += u.get("output_tokens", 0)
        return totals


class ClaudePolicy:
    name = "claude"

    def __init__(self, fallback, model=None, effort=None, cache=None, offline=False):
        load_env()
        self.fallback = fallback
        self.model = model or llm_model()
        self.effort = effort or llm_effort()
        self.cache = cache or LLMCache()
        self.offline = offline
        self.client = None if offline else anthropic.Anthropic(max_retries=4)
        self.keys_used = set()
        self.stats = {"calls": 0, "cache_hits": 0, "errors": 0, "fallbacks": 0}

    def _prompt(self, case):
        return (
            case.render()
            + "\n\nAllowed actions now: "
            + ", ".join(case.allowed_actions())
            + "\nChoose the next action."
        )

    def _key(self, prompt):
        payload = json.dumps({"model": self.model, "effort": self.effort, "system": SYSTEM_PROMPT, "prompt": prompt})
        return hashlib.sha256(payload.encode()).hexdigest()

    def _call(self, prompt):
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            output_format=LLMDecision,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return None, usage, response.stop_reason
        return response.parsed_output.model_dump(), usage, response.stop_reason

    def decide(self, case):
        prompt = self._prompt(case)
        key = self._key(prompt)
        self.keys_used.add(key)
        cached = self.cache.get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            parsed = cached
        elif self.offline:
            self.stats["fallbacks"] += 1
            decision = self.fallback.decide(case)
            decision.source = "rule-fallback(offline)"
            return decision
        else:
            try:
                parsed, usage, stop = self._call(prompt)
                self.stats["calls"] += 1
            except anthropic.APIError as exc:
                self.stats["errors"] += 1
                decision = self.fallback.decide(case)
                decision.source = f"rule-fallback({type(exc).__name__})"
                return decision
            if parsed is None:
                self.stats["fallbacks"] += 1
                decision = self.fallback.decide(case)
                decision.source = f"rule-fallback({stop})"
                return decision
            self.cache.put(key, self.model, prompt, parsed, usage)
        if parsed["action"] not in case.allowed_actions():
            self.stats["fallbacks"] += 1
            decision = self.fallback.decide(case)
            decision.source = "rule-fallback(disallowed)"
            return decision
        return Decision(
            action=parsed["action"],
            rationale=parsed["rationale"],
            watch_minutes=int(min(max(parsed.get("watch_minutes") or 30, 15), 240)),
            explanation=parsed["explanation"],
            source="claude",
        )
