import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SYNTHEA_CSV = DATA_DIR / "synthea" / "csv"
DB_PATH = DATA_DIR / "healthmon.db"
STREAM_DIR = DATA_DIR / "streams"
LLM_CACHE_PATH = DATA_DIR / "llm_cache.db"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TOOLS_DIR = ROOT / "tools"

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

DEFAULT_MODEL = "claude-opus-5-5"


def load_env():
    env_path = ROOT / ".env"
    if env_path.exists():
        from dotenv import load_dotenv

        load_dotenv(env_path)
    if os.environ.get("ANTHROPIC_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_KEY"]


def llm_model():
    return os.environ.get("HEALTHMON_MODEL", DEFAULT_MODEL)


def llm_effort():
    return os.environ.get("HEALTHMON_EFFORT", "medium")


def java_home():
    if os.environ.get("JAVA_HOME") and (Path(os.environ["JAVA_HOME"]) / "bin" / "java").exists():
        return os.environ["JAVA_HOME"]
    for candidate in sorted(TOOLS_DIR.glob("jdk-17*")):
        home = candidate / "Contents" / "Home"
        if (home / "bin" / "java").exists():
            return str(home)
        if (candidate / "bin" / "java").exists():
            return str(candidate)
    return None
