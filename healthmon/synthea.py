from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import SYNTHEA_CSV

LOINC_VITALS = {
    "8867-4": "hr",
    "8480-6": "sbp",
    "8462-4": "dbp",
    "2708-6": "spo2",
    "59408-5": "spo2",
    "8310-5": "temp",
    "9279-1": "rr",
    "39156-5": "bmi",
}

CONDITION_FLAGS = {
    "hypertension": ["hypertension"],
    "copd": ["chronic obstructive bronchitis", "pulmonary emphysema", "chronic obstructive pulmonary"],
    "heart_failure": ["heart failure"],
    "afib": ["atrial fibrillation"],
    "ischemic_heart_disease": ["ischemic heart disease", "myocardial infarction"],
    "diabetes": ["diabetes mellitus type 2"],
    "ckd": ["chronic kidney disease"],
    "asthma": ["asthma"],
    "sleep_apnea": ["sleep apnea"],
    "anemia": ["anemia"],
    "obesity": ["body mass index 30+", "obesity"],
}

MEDICATION_FLAGS = {
    "beta_blocker": ["metoprolol", "atenolol", "carvedilol", "propranolol", "bisoprolol", "nebivolol", "labetalol"],
    "rate_control": ["verapamil", "diltiazem", "digoxin"],
    "antihypertensive": ["lisinopril", "amlodipine", "hydrochlorothiazide", "losartan", "valsartan", "chlorthalidone"],
    "bronchodilator": ["albuterol", "salmeterol", "tiotropium", "ipratropium", "budesonide", "fluticasone"],
}

HISTORY_YEARS = 5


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

    def summary(self):
        lines = [f"Age {self.age}, sex {self.sex}."]
        active = self.condition_flags()
        lines.append("Key chronic conditions: " + (", ".join(active) if active else "none recorded") + ".")
        if self.conditions:
            lines.append("Active diagnoses in record: " + "; ".join(self.conditions[:12]) + ".")
        if self.medication_flags():
            lines.append("Medication classes: " + ", ".join(self.medication_flags()) + ".")
        if self.medications:
            lines.append("Active medications: " + "; ".join(self.medications[:10]) + ".")
        parts = []
        for vital in ["hr", "sbp", "dbp", "spo2", "temp", "rr", "bmi"]:
            h = self.history.get(vital)
            if h and h.get("count", 0) > 0:
                parts.append(f"{vital} median {h['median']:.1f} (n={h['count']}, last {h['last']:.1f} on {h['last_date']})")
        if parts:
            lines.append(f"Clinic vital-sign history (last {HISTORY_YEARS} years): " + "; ".join(parts) + ".")
        lines.append(f"Encounters in last 2 years: {self.encounters_2y}.")
        return "\n".join(lines)


def _match_flags(descriptions, table):
    lowered = [d.lower() for d in descriptions]
    return {flag: any(any(k in d for k in keys) for d in lowered) for flag, keys in table.items()}


def load_tables(csv_dir=None):
    csv_dir = csv_dir or SYNTHEA_CSV
    patients = pd.read_csv(csv_dir / "patients.csv", usecols=["Id", "BIRTHDATE", "DEATHDATE", "GENDER"])
    conditions = pd.read_csv(csv_dir / "conditions.csv", usecols=["START", "STOP", "PATIENT", "DESCRIPTION"])
    medications = pd.read_csv(csv_dir / "medications.csv", usecols=["START", "STOP", "PATIENT", "DESCRIPTION"])
    encounters = pd.read_csv(csv_dir / "encounters.csv", usecols=["START", "PATIENT"])
    observations = pd.read_csv(
        csv_dir / "observations.csv",
        usecols=["DATE", "PATIENT", "CODE", "VALUE"],
        dtype={"CODE": str, "VALUE": str},
    )
    return patients, conditions, medications, encounters, observations


def extract_history_vitals(observations, reference_date):
    obs = observations[observations["CODE"].isin(LOINC_VITALS)].copy()
    obs["vital"] = obs["CODE"].map(LOINC_VITALS)
    obs["value"] = pd.to_numeric(obs["VALUE"], errors="coerce")
    obs["date"] = pd.to_datetime(obs["DATE"], utc=True)
    obs = obs.dropna(subset=["value"])
    cutoff = reference_date - pd.DateOffset(years=HISTORY_YEARS)
    obs = obs[obs["date"] >= cutoff]
    obs = obs.rename(columns={"PATIENT": "patient_id"})
    obs["date"] = obs["date"].dt.strftime("%Y-%m-%d")
    return obs[["patient_id", "date", "vital", "value"]].sort_values(["patient_id", "vital", "date"])


def summarize_history(history_vitals):
    grouped = history_vitals.groupby(["patient_id", "vital"])
    stats = grouped["value"].agg(["mean", "median", "std", "count", "last"]).reset_index()
    stats["last_date"] = grouped["date"].last().values
    stats["std"] = stats["std"].fillna(0.0)
    out = {}
    for row in stats.itertuples(index=False):
        out.setdefault(row.patient_id, {})[row.vital] = {
            "mean": round(float(row.mean), 2),
            "median": round(float(row.median), 2),
            "std": round(float(row.std), 2),
            "count": int(row.count),
            "last": round(float(row.last), 2),
            "last_date": row.last_date,
        }
    return out


def build_profiles(csv_dir=None, min_age=25, max_age=90):
    patients, conditions, medications, encounters, observations = load_tables(csv_dir)
    reference_date = pd.to_datetime(observations["DATE"], utc=True).max()

    patients = patients[patients["DEATHDATE"].isna()].copy()
    birth = pd.to_datetime(patients["BIRTHDATE"], utc=True)
    patients["age"] = ((reference_date - birth).dt.days / 365.25).astype(int)
    patients = patients[(patients["age"] >= min_age) & (patients["age"] <= max_age)]
    keep = set(patients["Id"])

    active_cond = conditions[conditions["PATIENT"].isin(keep) & conditions["STOP"].isna()]
    active_cond = active_cond[active_cond["DESCRIPTION"].str.contains(r"\((?:disorder|finding)\)", regex=True)]
    social = r"employment|education|labor force|social|violence|criminal|housing|transport|stress|abuse|unemployed|medication review|received|educated|misuses|risk activity|refugee|income|insurance"
    active_cond = active_cond[~active_cond["DESCRIPTION"].str.contains(social, case=False, regex=True)]
    cond_by_patient = active_cond.groupby("PATIENT")["DESCRIPTION"].agg(lambda s: sorted(set(s)))

    active_meds = medications[medications["PATIENT"].isin(keep) & medications["STOP"].isna()]
    meds_by_patient = active_meds.groupby("PATIENT")["DESCRIPTION"].agg(lambda s: sorted(set(s)))

    enc = encounters[encounters["PATIENT"].isin(keep)].copy()
    enc["START"] = pd.to_datetime(enc["START"], utc=True)
    enc_counts = enc[enc["START"] >= reference_date - pd.DateOffset(years=2)].groupby("PATIENT").size()

    history_vitals = extract_history_vitals(observations[observations["PATIENT"].isin(keep)], reference_date)
    history = summarize_history(history_vitals)

    profiles = []
    for row in patients.sort_values("Id").itertuples(index=False):
        conds = list(cond_by_patient.get(row.Id, []))
        meds = list(meds_by_patient.get(row.Id, []))
        flags = _match_flags(conds, CONDITION_FLAGS)
        flags.update(_match_flags(meds, MEDICATION_FLAGS))
        bmi = history.get(row.Id, {}).get("bmi")
        if bmi and bmi["last"] >= 30:
            flags["obesity"] = True
        profiles.append(
            PatientProfile(
                patient_id=row.Id,
                age=int(row.age),
                sex=row.GENDER,
                flags=flags,
                conditions=[c.replace(" (disorder)", "").replace(" (finding)", "") for c in conds],
                medications=meds,
                history=history.get(row.Id, {}),
                encounters_2y=int(enc_counts.get(row.Id, 0)),
            )
        )
    history_vitals = history_vitals[history_vitals["patient_id"].isin({p.patient_id for p in profiles})]
    return profiles, history_vitals, reference_date


def profiles_frame(profiles):
    rows = []
    for p in profiles:
        row = {"patient_id": p.patient_id, "age": p.age, "sex": p.sex, "encounters_2y": p.encounters_2y}
        row.update({f"flag_{k}": bool(v) for k, v in p.flags.items()})
        for vital in ["hr", "sbp", "dbp", "spo2", "temp"]:
            h = p.history.get(vital, {})
            row[f"hist_{vital}_median"] = h.get("median", np.nan)
            row[f"hist_{vital}_count"] = h.get("count", 0)
        rows.append(row)
    return pd.DataFrame(rows)
