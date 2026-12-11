import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", category=RuntimeWarning)

from healthmon import db
from healthmon.config import DATA_DIR, EVAL_START, FIGURES_DIR, RESULTS_DIR, STREAM_DIR, SYNTHEA_CSV, VITAL_LABELS
from healthmon.environment import PatientEnvironment
from healthmon.monitors.agent import AgentConfig, AutonomousAgent, make_policy
from healthmon.monitors.policies import clock
from healthmon.monitors.threshold import ThresholdMonitor
from healthmon.pipeline import events_from_frame, load_events, load_meta, load_patient_frame, manifest
from healthmon.plots import KIND_LABELS

COLOR_A = "#eb6834"
COLOR_B = "#2a78d6"
COLOR_C = "#1baf7a"
MUTED = "#9c9a92"
ANOMALY_FILL = "rgba(42,120,214,0.14)"
BENIGN_FILL = "rgba(156,154,146,0.16)"
PANELS = [("hr", "Heart rate"), ("spo2", "SpO2"), ("temp", "Temperature"), ("sbp", "Blood pressure")]

st.set_page_config(page_title="Autonomous Health Monitoring", layout="wide")


@st.cache_resource
def context():
    conn = db.connect()
    profiles = {p.patient_id: p for p in db.load_profiles(conn)}
    conn.close()
    return profiles, load_events(), load_meta(), manifest()


@st.cache_data
def patient_frame(pid):
    return load_patient_frame(pid)


@st.cache_data
def agent_features(pid):
    profiles, _, _, _ = context()
    agent = AutonomousAgent(AgentConfig(), make_policy(AgentConfig()), db.connect(":memory:"), "demo")
    baseline, feats = agent.prepare(patient_frame(pid), profiles[pid])
    return feats[[f"{v}_exp" for v in ["hr", "spo2", "temp", "sbp", "dbp"]] + ["trigger"]]


def run_options():
    conn = db.connect()
    rows = conn.execute("SELECT DISTINCT run_id, system FROM agent_cases").fetchall()
    conn.close()
    return sorted(rows)


def stored_cases(run_id, system, pid):
    conn = db.connect()
    cases = db.load_cases(conn, run_id, system, pid)
    alarms = db.load_alarms(conn, run_id, None, pid)
    conn.close()
    return cases, alarms


def run_live(pid, policy_name):
    profiles, events, meta, _ = context()
    config = AgentConfig(name=f"live_{policy_name}", policy=policy_name)
    conn = db.connect()
    db.clear_run(conn, "demo", config.name)
    agent = AutonomousAgent(config, make_policy(config), conn, "demo", config.name)
    frame = patient_frame(pid)
    evs = events_from_frame(events[events.patient_id == pid])
    seed = int(meta.loc[meta.patient_id == pid, "seed"].iloc[0])
    alarms, cases, _, _ = agent.run(frame, profiles[pid], PatientEnvironment(frame, evs, seed), pid)
    for a in alarms:
        a["system"] = config.name
    db.save_alarms(conn, "demo", config.name, alarms)
    threshold = ThresholdMonitor().run(frame, pid, start=EVAL_START)
    db.clear_run(conn, "demo", "A_threshold_live")
    db.save_alarms(conn, "demo", "A_threshold_live", threshold)
    conn.close()
    return agent.policy


def vitals_figure(frame, feats, events, a_alarms, b_alarms, b_cases, now, reveal):
    view = frame[frame.t < now]
    hours = view.t / 60.0
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035, subplot_titles=[p[1] for p in PANELS])
    for row, (vital, _) in enumerate(PANELS, start=1):
        series = view[vital] if vital not in ("temp", "sbp") else view[vital].dropna()
        x = hours if vital not in ("temp", "sbp") else series.index.map(lambda i: frame.t[i] / 60.0)
        fig.add_trace(go.Scattergl(x=x, y=series, mode="lines", line=dict(color=MUTED, width=1), name=VITAL_LABELS[vital], showlegend=False,
                                   hovertemplate=f"%{{y}}<extra>{VITAL_LABELS[vital]}</extra>"), row=row, col=1)
        if vital == "sbp":
            dbp = view["dbp"].dropna()
            fig.add_trace(go.Scattergl(x=dbp.index.map(lambda i: frame.t[i] / 60.0), y=dbp, mode="lines", line=dict(color="#c3c2b7", width=1),
                                       showlegend=False, hovertemplate="%{y}<extra>Diastolic BP</extra>"), row=row, col=1)
        fig.add_trace(go.Scatter(x=hours, y=feats[f"{vital}_exp"].iloc[: len(view)], mode="lines", line=dict(color="#52514e", width=1.5, dash="dash"),
                                 name="Personal expected value", showlegend=row == 1, hovertemplate="expected %{y:.1f}<extra></extra>"), row=row, col=1)
    if reveal:
        for e in events.itertuples():
            if e.start >= now:
                continue
            fill = ANOMALY_FILL if e.is_anomaly else BENIGN_FILL
            fig.add_vrect(x0=e.start / 60, x1=min(e.end, now) / 60, fillcolor=fill, line_width=0, layer="below",
                          annotation_text=KIND_LABELS.get(e.kind, e.kind), annotation_position="top left", annotation_font_size=10, row=1, col=1)
            for row in range(2, 5):
                fig.add_vrect(x0=e.start / 60, x1=min(e.end, now) / 60, fillcolor=fill, line_width=0, layer="below", row=row, col=1)
    ymax = np.nanmax(view["hr"]) if len(view) else 100
    for alarms, color, name, y in [(a_alarms, COLOR_A, "System A alarm", ymax * 1.06), (b_alarms, COLOR_B, "System B escalation", ymax * 1.12)]:
        al = alarms[alarms.t < now]
        fig.add_trace(go.Scatter(x=al.t / 60, y=np.full(len(al), y), mode="markers", marker=dict(symbol="triangle-down", size=11, color=color, line=dict(color="white", width=1.5)),
                                 name=name, text=al.reason, hovertemplate="%{text}<extra>" + name + "</extra>"), row=1, col=1)
    mon = b_cases[(b_cases.t_open < now) & (b_cases.decision == "MONITOR")]
    fig.add_trace(go.Scatter(x=mon.t_open / 60, y=np.full(len(mon), ymax * 1.12), mode="markers", marker=dict(symbol="line-ns-open", size=10, color=COLOR_B, line=dict(width=1.5)),
                             name="Agent case closed as MONITOR", text=mon.explanation, hovertemplate="MONITOR: %{text}<extra></extra>"), row=1, col=1)
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.06, x=0), hovermode="x unified",
                      plot_bgcolor="#fcfcfb", paper_bgcolor="#fcfcfb")
    fig.update_xaxes(gridcolor="#e4e3df", range=[max(0, now / 60 - 24), max(now / 60, 1)])
    fig.update_yaxes(gridcolor="#e4e3df")
    fig.update_xaxes(title_text="Simulated hour", row=4, col=1)
    return fig


def page_monitor():
    profiles, events, meta, man = context()
    st.sidebar.subheader("Patient")
    kinds = ["any"] + sorted(events.kind.unique())
    kind = st.sidebar.selectbox("Scenario contains", kinds, index=kinds.index("subtle_deviation") if "subtle_deviation" in kinds else 0,
                                format_func=lambda k: "Any patient" if k == "any" else KIND_LABELS.get(k, k))
    ids = sorted(meta.patient_id) if kind == "any" else sorted(events[events.kind == kind].patient_id.unique())
    pid = st.sidebar.selectbox("Patient", ids, format_func=lambda p: f"{p[:8]} · {profiles[p].short_label()}")
    runs = run_options()
    labels = {f"{r} / {s}": (r, s) for r, s in runs}
    default = next((k for k in labels if k.startswith("main / B_agent")), next(iter(labels), None))
    choice = st.sidebar.selectbox("Agent run to display", list(labels), index=list(labels).index(default) if default else 0)
    reveal = st.sidebar.toggle("Reveal ground-truth events", value=True)

    st.sidebar.subheader("Run live")
    policy_name = st.sidebar.radio("Agent decision policy", ["rule", "claude"], horizontal=True)
    if st.sidebar.button("Run agent on this patient now"):
        with st.spinner("Agent is monitoring the stream..."):
            policy = run_live(pid, policy_name)
        stats = getattr(policy, "stats", None)
        st.sidebar.success(f"Done. {stats}" if stats else "Done.")
        choice = f"demo / live_{policy_name}"
        labels[choice] = ("demo", f"live_{policy_name}")

    run_id, system = labels[choice]
    frame = patient_frame(pid)
    feats = agent_features(pid)
    cases, alarms = stored_cases(run_id, system, pid)
    b_alarms = alarms[alarms.system == system]
    a_system = "A_threshold_live" if run_id == "demo" else "A_threshold"
    a_alarms = alarms[alarms.system == a_system]
    if a_alarms.empty and run_id != "main":
        a_alarms = stored_cases("main", "B_agent", pid)[1].query("system == 'A_threshold'")
    pev = events[events.patient_id == pid].sort_values("start")
    n = len(frame)

    if "now" not in st.session_state or st.session_state.get("pid") != pid:
        st.session_state.now = n
        st.session_state.pid = pid
    c1, c2, c3 = st.columns([6, 1, 1])
    with c1:
        now = st.slider("Simulated time (minutes since start)", EVAL_START, n, st.session_state.now, step=10, format="%d")
    with c2:
        play = st.button("▶ Replay stream")
    with c3:
        speed = st.selectbox("Speed", [30, 60, 120], index=1, format_func=lambda s: f"{s} min/frame")
    st.session_state.now = now

    left, right = st.columns([3, 2])
    chart = left.empty()
    if play:
        for t in range(max(EVAL_START, now - 24 * 60 if now == n else now), n + 1, speed):
            chart.plotly_chart(vitals_figure(frame, feats, pev, a_alarms, b_alarms, cases, t, reveal), width="stretch", key=f"live{t}")
            time.sleep(0.15)
        st.session_state.now = n
    else:
        chart.plotly_chart(vitals_figure(frame, feats, pev, a_alarms, b_alarms, cases, now, reveal), width="stretch")

    with right:
        p = profiles[pid]
        st.markdown(f"**Patient {pid[:8]}** · {p.age} {p.sex}")
        with st.expander("Medical record (Synthea)", expanded=False):
            st.text(p.summary())
        a_now = a_alarms[a_alarms.t < now]
        b_now = b_alarms[b_alarms.t < now]
        m1, m2, m3 = st.columns(3)
        m1.metric("System A alarms", len(a_now))
        m2.metric("System B escalations", len(b_now))
        m3.metric("Agent cases", int((cases.t_open < now).sum()))
        if reveal and len(pev):
            st.markdown("**Ground-truth events**")
            st.dataframe(
                pev.assign(when=pev.start.map(clock), until=pev.end.map(clock), type=pev.kind.map(lambda k: KIND_LABELS.get(k, k)),
                           anomaly=pev.is_anomaly.astype(bool))[["type", "anomaly", "when", "until"]],
                hide_index=True, width="stretch",
            )
        st.markdown("**Agent case log**")
        visible = cases[cases.t_open < now].sort_values("t_open", ascending=False)
        if visible.empty:
            st.caption("No cases opened yet.")
        for c in visible.head(25).itertuples():
            steps = json.loads(c.steps)
            chain = " → ".join(s["action"] for s in steps)
            icon = "🔴" if c.decision == "ESCALATE" else "🔵"
            with st.expander(f"{icon} {clock(c.t_open)} · {', '.join(json.loads(c.vitals))} · {chain}"):
                for i, s in enumerate(steps, 1):
                    st.markdown(f"**{i}. {s['action']}** _({s.get('source', '')})_ — {s.get('rationale', '')}")
                    if s.get("result_text"):
                        st.caption(s["result_text"])


def page_results():
    st.header("Experiment results")
    main = RESULTS_DIR / "main_metrics.csv"
    if not main.exists():
        st.info("Run `python -m healthmon main` first.")
        return
    m = pd.read_csv(main).set_index("system")
    cols = st.columns(4)
    a, b = m.loc["A_threshold"], m.loc["B_agent"]
    cols[0].metric("Events detected (B vs A)", f"{b.event_recall:.1%}", f"{(b.event_recall - a.event_recall) * 100:+.1f} pts")
    cols[1].metric("False alarms / patient-day", f"{b.false_alarms_per_patient_day:.2f}", f"{b.false_alarms_per_patient_day - a.false_alarms_per_patient_day:+.2f}", delta_color="inverse")
    cols[2].metric("Alarm precision", f"{b.alarm_precision:.1%}", f"{(b.alarm_precision - a.alarm_precision) * 100:+.1f} pts")
    cols[3].metric("Subtle deviations caught", f"{b.personalized_recall:.1%}", f"{(b.personalized_recall - a.personalized_recall) * 100:+.1f} pts")
    show = ["event_recall", "alarm_precision", "false_alarms_per_patient_day", "normal_patient_false_alarm_rate", "benign_event_false_alarm_rate",
            "median_delay_min", "personalized_recall", "chronic_false_alarms_per_patient_day", "patient_accuracy", "patient_f1"]
    st.dataframe(m[show].T.round(3), width="stretch")
    tabs = st.tabs(["Operating points", "By anomaly type", "Benign events", "Ablation", "Cold start", "Claude vs rules", "Example"])
    figs = [["operating_points"], ["recall_by_kind", "delay_by_kind"], ["benign_false_alarms"], ["ablation"], ["coldstart"], ["llm_comparison"], ["example_subtle_deviation"]]
    for tab, names in zip(tabs, figs):
        with tab:
            for name in names:
                path = FIGURES_DIR / f"{name}.png"
                if path.exists():
                    st.image(str(path), width="stretch")
                else:
                    st.caption(f"{name}.png not generated yet.")
            if names == ["llm_comparison"] and (RESULTS_DIR / "llm_metrics.csv").exists():
                st.dataframe(pd.read_csv(RESULTS_DIR / "llm_metrics.csv").set_index("system")[show].T.round(3), width="stretch")
                usage = json.load(open(RESULTS_DIR / "llm_usage.json"))
                st.json({"stats": usage["stats"], "usage": usage["usage"]})
            if names == ["ablation"] and (RESULTS_DIR / "ablation_metrics.csv").exists():
                st.dataframe(pd.read_csv(RESULTS_DIR / "ablation_metrics.csv").set_index("system")[show + ["cases", "steps_per_case"]].round(3), width="stretch")


def page_data():
    profiles, events, meta, man = context()
    st.header("Data: volume, velocity, variety")
    synthea_size = sum(f.stat().st_size for f in SYNTHEA_CSV.glob("*.csv")) / 1e9
    stream_size = sum(f.stat().st_size for f in (STREAM_DIR / "vitals").glob("*.parquet")) / 1e6
    c = st.columns(4)
    c[0].metric("Synthea patients (adults, alive)", f"{len(profiles):,}")
    c[1].metric("Synthea CSV", f"{synthea_size:.2f} GB")
    c[2].metric("Simulated minute records", f"{man['rows']:,}")
    c[3].metric("Stream Parquet", f"{stream_size:.0f} MB")
    st.markdown(
        f"- **Volume**: {len(profiles):,} longitudinal Synthea records (18 CSV tables) and {man['rows']:,} timestamped wearable records "
        f"({man['days']} days per patient, 1-minute HR/SpO2/steps, 5-minute temperature, 15-minute blood pressure).\n"
        f"- **Velocity**: each patient emits one record per minute; the agent processes the stream causally (only past data), "
        f"so the same code runs record-by-record in the replay above.\n"
        f"- **Variety**: structured diagnoses and medications, numeric vitals, time series, free-text patient check-ins, and JSON agent decision logs."
    )
    counts = events.groupby(["kind", "is_anomaly"]).size().reset_index(name="events")
    counts["type"] = counts.kind.map(lambda k: KIND_LABELS.get(k, k))
    st.dataframe(counts[["type", "is_anomaly", "events"]], hide_index=True)
    flags = pd.Series([k for p in profiles.values() for k, v in p.flags.items() if v]).value_counts().rename("patients")
    st.bar_chart(flags)
    spark = RESULTS_DIR / "spark_benchmark.json"
    if spark.exists():
        st.subheader("PySpark batch jobs")
        st.json(json.load(open(spark)))


page = st.sidebar.radio("View", ["Live monitor", "Experiment results", "Data & 3Vs"])
st.sidebar.divider()
if page == "Live monitor":
    st.title("Traditional vs. autonomous personalized monitoring")
    page_monitor()
elif page == "Experiment results":
    page_results()
else:
    page_data()
