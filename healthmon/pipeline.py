import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import db
from .config import DEFAULT_DAYS, DEFAULT_SEED, EVAL_START, STREAM_DIR, VITALS
from .scenarios import Event
from .simulator import HealthStateEngine, patient_seed
from .synthea import build_profiles, profiles_frame

PART_SIZE = 50
PROCESSED_DIR = STREAM_DIR.parent / "processed"


def ingest(csv_dir=None, log=print):
    start = time.time()
    profiles, history_vitals, reference = build_profiles(csv_dir)
    conn = db.connect()
    db.save_profiles(conn, profiles)
    db.save_history_vitals(conn, history_vitals)
    conn.close()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame = profiles_frame(profiles)
    frame.to_parquet(PROCESSED_DIR / "profiles.parquet", index=False)
    history_vitals.to_parquet(PROCESSED_DIR / "history_vitals.parquet", index=False)
    log(f"ingested {len(profiles)} patients, {len(history_vitals)} historical vital readings (reference {reference.date()}) in {time.time() - start:.1f}s")
    return profiles


def _simulate_part(args):
    part, items, days, anomaly_prob = args
    engine = HealthStateEngine(days=days, anomaly_prob=anomaly_prob)
    frames, events, meta = [], [], []
    for index, profile, seed in items:
        sim = engine.simulate(profile, seed)
        frames.append(sim.frame)
        events.append(sim.events_frame())
        meta.append({"patient_id": profile.patient_id, "index": index, "seed": seed, "part": part, **asdict(sim.physiology)})
    frame = pd.concat(frames, ignore_index=True)
    frame.to_parquet(STREAM_DIR / "vitals" / f"part-{part:03d}.parquet", index=False)
    hourly = frame.assign(hour=frame["t"] // 60).groupby(["patient_id", "hour"])[VITALS + ["steps"]].mean().reset_index()
    return pd.concat(events, ignore_index=True), pd.DataFrame(meta), hourly, len(frame)


def simulate(days=DEFAULT_DAYS, seed=DEFAULT_SEED, anomaly_prob=0.5, limit=None, workers=8, log=print):
    start = time.time()
    conn = db.connect()
    profiles = db.load_profiles(conn)
    if limit:
        profiles = profiles[:limit]
    (STREAM_DIR / "vitals").mkdir(parents=True, exist_ok=True)
    for old in (STREAM_DIR / "vitals").glob("part-*.parquet"):
        old.unlink()
    items = [(i, p, patient_seed(seed, i)) for i, p in enumerate(profiles)]
    parts = [(k, items[k * PART_SIZE : (k + 1) * PART_SIZE], days, anomaly_prob) for k in range((len(items) + PART_SIZE - 1) // PART_SIZE)]
    events, meta, hourly, rows = [], [], [], 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ev, me, hr, n in pool.map(_simulate_part, parts):
            events.append(ev)
            meta.append(me)
            hourly.append(hr)
            rows += n
    events = pd.concat(events, ignore_index=True)
    meta = pd.concat(meta, ignore_index=True)
    hourly = pd.concat(hourly, ignore_index=True)
    events.to_parquet(STREAM_DIR / "events.parquet", index=False)
    meta.to_parquet(STREAM_DIR / "patients.parquet", index=False)
    db.save_events(conn, events)
    db.save_hourly(conn, hourly)
    conn.close()
    with open(STREAM_DIR / "manifest.json", "w") as f:
        json.dump({"days": days, "seed": seed, "anomaly_prob": anomaly_prob, "patients": len(profiles), "rows": rows, "eval_start": EVAL_START}, f, indent=2)
    log(f"simulated {len(profiles)} patients x {days} days = {rows:,} minute records, {len(events)} labelled events in {time.time() - start:.1f}s")


def manifest():
    with open(STREAM_DIR / "manifest.json") as f:
        return json.load(f)


def load_events():
    return pd.read_parquet(STREAM_DIR / "events.parquet")


def load_meta():
    return pd.read_parquet(STREAM_DIR / "patients.parquet")


def part_files():
    return sorted((STREAM_DIR / "vitals").glob("part-*.parquet"))


def load_patient_frame(patient_id, meta=None):
    meta = meta if meta is not None else load_meta()
    part = int(meta.loc[meta["patient_id"] == patient_id, "part"].iloc[0])
    frame = pd.read_parquet(STREAM_DIR / "vitals" / f"part-{part:03d}.parquet", filters=[("patient_id", "==", patient_id)])
    return frame.reset_index(drop=True)


def events_from_frame(frame):
    out = []
    for row in frame.itertuples(index=False):
        params = json.loads(row.params)
        out.append(
            Event(
                event_id=int(row.event_id),
                kind=row.kind,
                start=int(row.start),
                end=int(row.end),
                is_anomaly=bool(row.is_anomaly),
                vital=row.vital,
                onset=int(params.get("onset", 1)),
                offset=int(params.get("offset", 1)),
                deltas=params.get("deltas", {}),
                params={k: v for k, v in params.items() if k not in ("deltas", "onset", "offset")},
            )
        )
    return out


def iter_part(path, events, meta, profiles_by_id):
    frame = pd.read_parquet(path)
    by_event = {pid: g for pid, g in events.groupby("patient_id")}
    seeds = dict(zip(meta["patient_id"], meta["seed"]))
    for pid, g in frame.groupby("patient_id", sort=False):
        ev = by_event.get(pid, events.iloc[0:0])
        yield pid, g.reset_index(drop=True), events_from_frame(ev), int(seeds[pid]), profiles_by_id.get(pid)
