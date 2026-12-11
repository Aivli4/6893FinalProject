import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .config import MINUTES_PER_DAY

DETECTION_GRACE = 60
BENIGN_GRACE = 30
CHRONIC_FLAGS = ["copd", "hypertension", "afib", "heart_failure", "sleep_apnea"]


def label_alarms(alarms, events, eval_start, eval_end):
    alarms = alarms[(alarms["t"] >= eval_start) & (alarms["t"] < eval_end)].copy()
    alarms["true_positive"] = False
    alarms["event_id"] = -1
    anomalies = events[events["is_anomaly"] == 1]
    by_patient = {pid: g for pid, g in anomalies.groupby("patient_id")}
    tp = np.zeros(len(alarms), dtype=bool)
    eid = np.full(len(alarms), -1)
    for i, (pid, t) in enumerate(zip(alarms["patient_id"].to_numpy(), alarms["t"].to_numpy())):
        g = by_patient.get(pid)
        if g is None:
            continue
        hit = g[(g["start"] <= t) & (t <= g["end"] + g["offset"] + DETECTION_GRACE)]
        if len(hit):
            tp[i] = True
            eid[i] = int(hit["event_id"].iloc[0])
    alarms["true_positive"] = tp
    alarms["event_id"] = eid
    return alarms


def event_detection(alarms, events):
    anomalies = events[events["is_anomaly"] == 1].copy()
    first = (
        alarms[alarms["true_positive"]]
        .groupby(["patient_id", "event_id"])["t"]
        .min()
        .rename("first_alarm")
        .reset_index()
    )
    anomalies = anomalies.merge(first, on=["patient_id", "event_id"], how="left")
    anomalies["detected"] = anomalies["first_alarm"].notna()
    anomalies["delay"] = anomalies["first_alarm"] - anomalies["start"]
    return anomalies


def benign_false_alarms(alarms, events):
    benign = events[events["is_anomaly"] == 0].copy()
    fp = alarms[~alarms["true_positive"]]
    by_patient = {pid: g["t"].to_numpy() for pid, g in fp.groupby("patient_id")}
    flagged = []
    for row in benign.itertuples(index=False):
        ts = by_patient.get(row.patient_id)
        flagged.append(bool(ts is not None and np.any((ts >= row.start) & (ts <= row.end + row.offset + BENIGN_GRACE))))
    benign["false_alarm"] = flagged
    return benign


def evaluate(alarms, events, patients, eval_start, eval_end, system=None):
    if system is not None:
        alarms = alarms[alarms["system"] == system]
    patient_ids = list(patients["patient_id"])
    alarms = alarms[alarms["patient_id"].isin(patient_ids)]
    events = events[events["patient_id"].isin(patient_ids)]
    labelled = label_alarms(alarms, events, eval_start, eval_end)
    detection = event_detection(labelled, events)
    benign = benign_false_alarms(labelled, events)
    eval_days = (eval_end - eval_start) / MINUTES_PER_DAY
    n_patients = len(patient_ids)
    fp = labelled[~labelled["true_positive"]]

    positive = set(events.loc[events["is_anomaly"] == 1, "patient_id"])
    detected_patients = set(detection.loc[detection["detected"], "patient_id"])
    alarmed = set(labelled["patient_id"])
    y_true = np.array([pid in positive for pid in patient_ids])
    y_pred = np.array([(pid in detected_patients) if pid in positive else (pid in alarmed) for pid in patient_ids])

    fp_counts = fp.groupby("patient_id").size()
    patients = patients.set_index("patient_id")
    chronic_mask = patients[[f"flag_{f}" for f in CHRONIC_FLAGS if f"flag_{f}" in patients]].any(axis=1)
    chronic_ids = set(chronic_mask[chronic_mask].index)
    other_ids = set(patient_ids) - chronic_ids

    def fa_rate(ids):
        if not ids:
            return float("nan")
        return float(fp_counts.reindex(list(ids)).fillna(0).sum() / (len(ids) * eval_days))

    negatives = [pid for pid in patient_ids if pid not in positive]
    subtle = detection[detection["kind"] == "subtle_deviation"]
    metrics = {
        "patients": n_patients,
        "anomalous_events": int(len(detection)),
        "alarms": int(len(labelled)),
        "true_alarms": int(labelled["true_positive"].sum()),
        "false_alarms": int(len(fp)),
        "event_recall": float(detection["detected"].mean()) if len(detection) else float("nan"),
        "alarm_precision": float(labelled["true_positive"].mean()) if len(labelled) else float("nan"),
        "false_alarms_per_patient_day": float(len(fp) / (n_patients * eval_days)),
        "normal_patient_false_alarm_rate": float(np.mean([pid in alarmed for pid in negatives])) if negatives else float("nan"),
        "benign_event_false_alarm_rate": float(benign["false_alarm"].mean()) if len(benign) else float("nan"),
        "median_delay_min": float(detection["delay"].median()) if detection["detected"].any() else float("nan"),
        "mean_delay_min": float(detection["delay"].mean()) if detection["detected"].any() else float("nan"),
        "patient_accuracy": float(accuracy_score(y_true, y_pred)),
        "patient_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "patient_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "patient_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "personalized_recall": float(subtle["detected"].mean()) if len(subtle) else float("nan"),
        "chronic_false_alarms_per_patient_day": fa_rate(chronic_ids),
        "other_false_alarms_per_patient_day": fa_rate(other_ids),
    }
    per_kind = (
        detection.groupby("kind")
        .agg(events=("detected", "size"), recall=("detected", "mean"), median_delay=("delay", "median"))
        .reset_index()
    )
    benign_kind = benign.groupby("kind").agg(events=("false_alarm", "size"), false_alarm_rate=("false_alarm", "mean")).reset_index()
    return metrics, per_kind, benign_kind, detection, labelled
