from dataclasses import dataclass, field

CONDITION_FLAGS = ("hypertension", "copd", "heart_failure", "afib", "sleep_apnea")
MEDICATION_FLAGS = ("beta_blocker",)

@dataclass
class PatientProfile:
    patient_id: str
    age: int
    sex: str
    flags: dict = field(default_factory=dict)
    conditions: list = field(default_factory=list)
    medications: list = field(default_factory=list)
    history: dict = field(default_factory=dict)
    encounters_2y: int = 0

    def has(self, flag):
        return bool(self.flags.get(flag))

    def history_value(self, vital, key="median", min_count=3):
        h = self.history.get(vital)
        if not h or h.get("count", 0) < min_count:
            return None
        return h.get(key)

    def condition_flags(self):
        return [k.replace("_", " ") for k in CONDITION_FLAGS if self.flags.get(k)]

    def medication_flags(self):
        return [k.replace("_", " ") for k in MEDICATION_FLAGS if self.flags.get(k)]

    def short_label(self):
        active = self.condition_flags()
        return f"{self.age}{self.sex} · " + (", ".join(active) if active else "no major chronic conditions")

