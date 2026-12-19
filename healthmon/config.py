from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

VITALS = ["hr", "spo2", "temp", "sbp", "dbp"]
VITAL_LABELS = {
    "hr": "Heart rate (bpm)",
    "spo2": "SpO2 (%)",
    "temp": "Temperature (°C)",
    "sbp": "Systolic BP (mmHg)",
    "dbp": "Diastolic BP (mmHg)",
}
MINUTES_PER_DAY = 1440
DEFAULT_DAYS = 3
EVAL_START = MINUTES_PER_DAY
START_TIME = "2026-11-02 00:00"
DEFAULT_SEED = 6893
