import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR, RESULTS_DIR, VITAL_LABELS

SERIES = {"B": "#2a78d6", "A": "#eb6834", "C": "#1baf7a", "D": "#eda100"}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
EVENT_FILL = "#cde2fb"
BENIGN_FILL = "#ecebe7"
KIND_LABELS = {
    "sudden_tachycardia": "Sudden tachycardia",
    "acute_hypoxemia": "Acute hypoxemia",
    "hypertensive_episode": "Hypertensive episode",
    "gradual_deterioration": "Gradual deterioration",
    "subtle_deviation": "Subtle personal deviation",
    "exercise": "Exercise",
    "sensor_noise": "Sensor artifacts",
    "sleep_deprivation": "Sleep deprivation",
    "missing_data": "Missing data",
}


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", facecolor=SURFACE)
    plt.close(fig)


def _grouped_bars(ax, categories, series, value_fmt="{:.0%}"):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(categories))
    for i, (label, values, color) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, values, width - 0.03, color=color, label=label, zorder=3)
        for b, v in zip(bars, values):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), value_fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.grid(axis="x", visible=False)


def fig_operating_points():
    m = pd.read_csv(RESULTS_DIR / "sweep_metrics.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    groups = [
        ("A: thresholds, persistence x1", m[m.system.str.match(r"A_.*_p1$")], SERIES["A"], "o", "-"),
        ("A: thresholds, persistence x3", m[m.system.str.match(r"A_.*_p3$")], SERIES["A"], "s", "--"),
        ("B: autonomous agent", m[m.system.str.startswith("B_")], SERIES["B"], "o", "-"),
    ]
    for label, g, color, marker, ls in groups:
        g = g.sort_values("false_alarms_per_patient_day")
        x = g.false_alarms_per_patient_day.clip(lower=1e-3)
        ax.plot(x, g.event_recall, ls, color=color, lw=2, marker=marker, ms=7, mec=SURFACE, mew=1.5, label=label, zorder=3)
    for system, text in [("A_s+0_p1", "A default"), ("B_z3.0", "B default")]:
        row = m[m.system == system].iloc[0]
        ax.annotate(text, (max(row.false_alarms_per_patient_day, 1e-3), row.event_recall), xytext=(8, -14), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("False alarms per patient-day (log scale)")
    ax.set_ylabel("Anomalous events detected")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Detection vs. false-alarm burden across operating points")
    ax.legend(loc="lower right")
    _save(fig, "operating_points")


def fig_per_kind():
    k = pd.read_csv(RESULTS_DIR / "main_per_kind.csv")
    order = ["sudden_tachycardia", "acute_hypoxemia", "hypertensive_episode", "gradual_deterioration", "subtle_deviation"]
    cats = [KIND_LABELS[o].replace(" ", "\n", 1) for o in order]
    a = k[k.system == "A_threshold"].set_index("kind").reindex(order)
    b = k[k.system == "B_agent"].set_index("kind").reindex(order)
    fig, ax = plt.subplots(figsize=(8, 4))
    _grouped_bars(ax, cats, [("A: thresholds", a.recall.values, SERIES["A"]), ("B: autonomous agent", b.recall.values, SERIES["B"])])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Events detected")
    ax.set_title("Detection rate by anomaly type")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.18))
    _save(fig, "recall_by_kind")

    fig, ax = plt.subplots(figsize=(8, 4))
    _grouped_bars(ax, cats, [("A: thresholds", a.median_delay.values, SERIES["A"]), ("B: autonomous agent", b.median_delay.values, SERIES["B"])], "{:.0f}")
    ax.set_ylabel("Median minutes from onset to first alarm")
    ax.set_title("Detection delay by anomaly type (detected events)")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.18))
    _save(fig, "delay_by_kind")


def fig_benign():
    k = pd.read_csv(RESULTS_DIR / "main_benign.csv")
    order = ["exercise", "sensor_noise", "sleep_deprivation", "missing_data"]
    a = k[k.system == "A_threshold"].set_index("kind").reindex(order)
    b = k[k.system == "B_agent"].set_index("kind").reindex(order)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _grouped_bars(ax, [KIND_LABELS[o] for o in order], [("A: thresholds", a.false_alarm_rate.values, SERIES["A"]), ("B: autonomous agent", b.false_alarm_rate.values, SERIES["B"])])
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Benign events with a false alarm")
    ax.set_title("False alarms during benign events")
    ax.legend(loc="upper right")
    _save(fig, "benign_false_alarms")


def _hbar(ax, labels, values, fmt, color=SERIES["B"]):
    y = np.arange(len(labels))
    bars = ax.barh(y, values, 0.6, color=color, zorder=3)
    for b, v in zip(bars, values):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def fig_ablation():
    m = pd.read_csv(RESULTS_DIR / "ablation_metrics.csv")
    labels = {
        "B_full": "Full agent",
        "B_no_history": "No medical history",
        "B_population_baseline": "Population baseline (no personalization)",
        "B_no_trend": "No trend / drift detector",
        "B_no_recheck_investigate": "No RECHECK / INVESTIGATE",
        "B_no_memory": "No case memory",
        "B_no_safety": "No safety rules",
    }
    m["label"] = m.system.map(labels)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    _hbar(axes[0], m.label, m.event_recall, "{:.1%}")
    axes[0].set_title("Events detected")
    axes[0].set_xlim(0, 1.15)
    _hbar(axes[1], m.label, m.false_alarms_per_patient_day, "{:.2f}")
    axes[1].set_title("False alarms / patient-day")
    axes[1].set_xlim(0, m.false_alarms_per_patient_day.max() * 1.3)
    _hbar(axes[2], m.label, m.median_delay_min, "{:.0f} min")
    axes[2].set_title("Median detection delay")
    axes[2].set_xlim(0, m.median_delay_min.max() * 1.3)
    fig.suptitle("Ablation: contribution of each agent component", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "ablation")


def fig_coldstart():
    m = pd.read_csv(RESULTS_DIR / "coldstart_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for history, color, label, ls in [(True, SERIES["B"], "With Synthea medical history", "-"), (False, SERIES["A"], "Without medical history", "--")]:
        g = m[m.use_history == history].sort_values("warmup_hours")
        axes[0].plot(g.warmup_hours, g.event_recall, ls, color=color, lw=2, marker="o", ms=7, mec=SURFACE, label=label)
        axes[1].plot(g.warmup_hours, g.personalized_recall, ls, color=color, lw=2, marker="o", ms=7, mec=SURFACE, label=label)
    for ax, title in zip(axes, ["All anomalous events detected", "Subtle personal deviations detected"]):
        ax.set_xlabel("Hours of patient data before monitoring starts")
        ax.set_xticks([0, 1, 3, 6, 12, 24])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title)
    axes[0].legend(loc="lower right")
    fig.suptitle("Cold start: medical history matters most before personal data accumulates", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "coldstart")


def fig_example_patient(kind="subtle_deviation"):
    from .experiments import _context
    from .monitors.agent import AgentConfig, AutonomousAgent, make_policy
    from .pipeline import load_patient_frame
    from . import db

    events, meta, profiles = _context()
    alarms = pd.read_csv(RESULTS_DIR / "main_alarms.csv")
    det = pd.read_csv(RESULTS_DIR / "main_detection.csv")
    cand = det[(det.kind == kind) & (det.system == "B_agent") & det.detected]
    a_det = det[(det.kind == kind) & (det.system == "A_threshold")].set_index("patient_id")["detected"]
    cand = cand[~cand.patient_id.map(a_det).fillna(False).astype(bool)]
    if cand.empty:
        return
    row = cand.sort_values("patient_id").iloc[0]
    pid = row.patient_id
    frame = load_patient_frame(pid, meta)
    agent = AutonomousAgent(AgentConfig(), make_policy(AgentConfig()), db.connect(":memory:"), "fig")
    _, feats = agent.prepare(frame, profiles[pid])
    vital = row.vital
    lo, hi = max(int(row.start) - 360, 1440), min(int(row.end) + 360, len(frame))
    t = frame.t.values[lo:hi] / 60.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axvspan(row.start / 60, row.end / 60, color=EVENT_FILL, zorder=0, label="Labelled anomaly")
    ax.plot(t, frame[vital].values[lo:hi], color="#b4b2ab", lw=0.8, zorder=2, label="Wearable reading")
    ax.plot(t, feats[f"{vital}_exp"].values[lo:hi], color=INK_2, lw=1.5, ls="--", zorder=3, label="Personal expected value")
    pa = alarms[(alarms.patient_id == pid) & alarms.t.between(lo, hi)]
    ymax = np.nanmax(frame[vital].values[lo:hi])
    for system, color, marker, label in [("A_threshold", SERIES["A"], "v", "A alarm"), ("B_agent", SERIES["B"], "v", "B escalation")]:
        s = pa[pa.system == system]
        ax.scatter(s.t / 60.0, np.full(len(s), ymax * 1.01), color=color, marker=marker, s=70, zorder=4, label=label, edgecolor=SURFACE)
    p = profiles[pid]
    ax.set_title(f"Example: {KIND_LABELS[kind].lower()} in {vital.upper()} missed by thresholds, escalated by the agent ({p.age}{p.sex})")
    ax.set_xlabel("Simulated hour")
    ax.set_ylabel(VITAL_LABELS[vital])
    ax.legend(loc="upper left", ncol=5, bbox_to_anchor=(0, -0.15))
    _save(fig, f"example_{kind}")


def fig_llm():
    path = RESULTS_DIR / "llm_metrics.csv"
    if not path.exists():
        return
    m = pd.read_csv(path).set_index("system")
    order = [("A_threshold", "A: thresholds", SERIES["A"]), ("B_agent_rule", "B: agent, rule policy", SERIES["B"]), ("B_agent_claude", "B: agent, Claude policy", SERIES["C"])]
    order = [o for o in order if o[0] in m.index]
    metrics = [("event_recall", "Events detected", "{:.0%}"), ("alarm_precision", "Alarm precision", "{:.0%}"), ("false_alarms_per_patient_day", "False alarms / patient-day", "{:.2f}"), ("median_delay_min", "Median delay (min)", "{:.0f}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (col, title, fmt) in zip(axes, metrics):
        vals = [m.loc[s, col] for s, _, _ in order]
        bars = ax.bar(range(len(order)), vals, 0.65, color=[c for _, _, c in order], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK_2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([l.split(": ")[0] if i == 0 else l.split(", ")[1].replace(" policy", "") for i, (_, l, _) in enumerate(order)])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
        if "%" in fmt:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    n = json.load(open(RESULTS_DIR / "llm_usage.json"))["patients"]
    fig.suptitle(f"Rule policy vs. Claude policy on the same {len(n)} patients", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, "llm_comparison")


def fig_data_overview():
    events = pd.read_parquet(RESULTS_DIR.parent / "data" / "streams" / "events.parquet")
    counts = events.groupby(["kind", "is_anomaly"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = [SERIES["B"] if a else "#9c9a92" for a in counts.is_anomaly]
    y = np.arange(len(counts))
    bars = ax.barh(y, counts.n, 0.6, color=colors, zorder=3)
    for b, v in zip(bars, counts.n):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels([KIND_LABELS[k] for k in counts.kind])
    ax.grid(axis="y", visible=False)
    ax.set_title("Labelled events in the simulated cohort (blue = anomaly, gray = benign)")
    _save(fig, "event_counts")


def make_all(log=print):
    _style()
    for fn in (fig_operating_points, fig_per_kind, fig_benign, fig_ablation, fig_coldstart, fig_example_patient, fig_llm, fig_data_overview):
        try:
            fn()
        except FileNotFoundError as exc:
            log(f"skipped {fn.__name__}: {exc}")
    log(f"figures written to {FIGURES_DIR}")
