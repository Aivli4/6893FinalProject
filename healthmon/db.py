import json
import sqlite3
from pathlib import Path

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    age INTEGER,
    sex TEXT,
    flags TEXT,
    conditions TEXT,
    medications TEXT,
    history TEXT,
    encounters_2y INTEGER
);
CREATE TABLE IF NOT EXISTS history_vitals (
    patient_id TEXT,
    date TEXT,
    vital TEXT,
    value REAL
);
CREATE INDEX IF NOT EXISTS idx_history_patient ON history_vitals(patient_id, vital);
CREATE TABLE IF NOT EXISTS events (
    patient_id TEXT,
    event_id INTEGER,
    kind TEXT,
    start INTEGER,
    end INTEGER,
    is_anomaly INTEGER,
    vital TEXT,
    params TEXT,
    PRIMARY KEY (patient_id, event_id)
);
CREATE TABLE IF NOT EXISTS hourly_vitals (
    patient_id TEXT,
    hour INTEGER,
    hr REAL,
    spo2 REAL,
    temp REAL,
    sbp REAL,
    dbp REAL,
    steps REAL,
    PRIMARY KEY (patient_id, hour)
);
CREATE TABLE IF NOT EXISTS agent_cases (
    run_id TEXT,
    system TEXT,
    patient_id TEXT,
    case_id INTEGER,
    t_open INTEGER,
    t_close INTEGER,
    vitals TEXT,
    severity REAL,
    decision TEXT,
    watch_minutes INTEGER,
    explanation TEXT,
    steps TEXT,
    PRIMARY KEY (run_id, system, patient_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_cases_lookup ON agent_cases(run_id, system, patient_id, t_open);
CREATE TABLE IF NOT EXISTS alarms (
    run_id TEXT,
    system TEXT,
    patient_id TEXT,
    t INTEGER,
    source TEXT,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_alarms_lookup ON alarms(run_id, system, patient_id);
"""


def connect(path=None):
    path = Path(path or DB_PATH)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.executescript(SCHEMA)
    return conn


def save_profiles(conn, profiles):
    conn.execute("DELETE FROM patients")
    conn.executemany(
        "INSERT INTO patients VALUES (?,?,?,?,?,?,?,?)",
        [
            (
                p.patient_id,
                p.age,
                p.sex,
                json.dumps(p.flags),
                json.dumps(p.conditions),
                json.dumps(p.medications),
                json.dumps(p.history),
                p.encounters_2y,
            )
            for p in profiles
        ],
    )
    conn.commit()


def save_history_vitals(conn, frame):
    conn.execute("DELETE FROM history_vitals")
    conn.executemany(
        "INSERT INTO history_vitals VALUES (?,?,?,?)",
        frame[["patient_id", "date", "vital", "value"]].itertuples(index=False, name=None),
    )
    conn.commit()


def load_profiles(conn=None):
    from .synthea import PatientProfile

    own = conn is None
    conn = conn or connect()
    rows = conn.execute(
        "SELECT patient_id, age, sex, flags, conditions, medications, history, encounters_2y FROM patients ORDER BY patient_id"
    ).fetchall()
    if own:
        conn.close()
    return [
        PatientProfile(
            patient_id=r[0],
            age=r[1],
            sex=r[2],
            flags=json.loads(r[3]),
            conditions=json.loads(r[4]),
            medications=json.loads(r[5]),
            history=json.loads(r[6]),
            encounters_2y=r[7],
        )
        for r in rows
    ]


def save_events(conn, events_frame):
    conn.execute("DELETE FROM events")
    conn.executemany(
        "INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
        events_frame[["patient_id", "event_id", "kind", "start", "end", "is_anomaly", "vital", "params"]].itertuples(
            index=False, name=None
        ),
    )
    conn.commit()


def save_hourly(conn, hourly):
    conn.execute("DELETE FROM hourly_vitals")
    conn.executemany(
        "INSERT INTO hourly_vitals VALUES (?,?,?,?,?,?,?,?)",
        hourly[["patient_id", "hour", "hr", "spo2", "temp", "sbp", "dbp", "steps"]].itertuples(index=False, name=None),
    )
    conn.commit()


def clear_run(conn, run_id, system=None):
    if system is None:
        conn.execute("DELETE FROM agent_cases WHERE run_id=?", (run_id,))
        conn.execute("DELETE FROM alarms WHERE run_id=?", (run_id,))
    else:
        conn.execute("DELETE FROM agent_cases WHERE run_id=? AND system=?", (run_id, system))
        conn.execute("DELETE FROM alarms WHERE run_id=? AND system=?", (run_id, system))
    conn.commit()


def save_alarms(conn, run_id, system, alarms):
    conn.executemany(
        "INSERT INTO alarms VALUES (?,?,?,?,?,?)",
        [(run_id, system, a["patient_id"], int(a["t"]), a["source"], a["reason"]) for a in alarms],
    )
    conn.commit()


class AgentMemory:
    def __init__(self, conn, run_id, system, patient_id):
        self.conn = conn
        self.run_id = run_id
        self.system = system
        self.patient_id = patient_id
        self._next_id = 1 + (
            conn.execute(
                "SELECT COALESCE(MAX(case_id), 0) FROM agent_cases WHERE run_id=? AND system=? AND patient_id=?",
                (run_id, system, patient_id),
            ).fetchone()[0]
        )

    def record_case(self, case):
        case_id = self._next_id
        self._next_id += 1
        self.conn.execute(
            "INSERT INTO agent_cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.run_id,
                self.system,
                self.patient_id,
                case_id,
                int(case["t_open"]),
                int(case["t_close"]),
                json.dumps(case["vitals"]),
                float(case["severity"]),
                case["decision"],
                int(case.get("watch_minutes") or 0),
                case.get("explanation", ""),
                json.dumps(case["steps"]),
            ),
        )
        self.conn.commit()
        return case_id

    def recent_cases(self, t, window_minutes):
        rows = self.conn.execute(
            "SELECT case_id, t_open, t_close, vitals, severity, decision, watch_minutes, explanation FROM agent_cases "
            "WHERE run_id=? AND system=? AND patient_id=? AND t_open<? AND t_open>=? ORDER BY t_open",
            (self.run_id, self.system, self.patient_id, int(t), int(t - window_minutes)),
        ).fetchall()
        return [
            {
                "case_id": r[0],
                "t_open": r[1],
                "t_close": r[2],
                "vitals": json.loads(r[3]),
                "severity": r[4],
                "decision": r[5],
                "watch_minutes": r[6],
                "explanation": r[7],
            }
            for r in rows
        ]

    def commit(self):
        self.conn.commit()


def load_cases(conn, run_id, system, patient_id=None):
    import pandas as pd

    query = "SELECT * FROM agent_cases WHERE run_id=? AND system=?"
    params = [run_id, system]
    if patient_id is not None:
        query += " AND patient_id=?"
        params.append(patient_id)
    return pd.read_sql_query(query + " ORDER BY patient_id, t_open", conn, params=params)


def load_alarms(conn, run_id, system=None, patient_id=None):
    import pandas as pd

    query = "SELECT * FROM alarms WHERE run_id=?"
    params = [run_id]
    if system is not None:
        query += " AND system=?"
        params.append(system)
    if patient_id is not None:
        query += " AND patient_id=?"
        params.append(patient_id)
    return pd.read_sql_query(query + " ORDER BY patient_id, t", conn, params=params)
