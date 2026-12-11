# Autonomous Personalized Health Monitoring (EE6893 Final Project)

The Windows release includes a separate closed-loop research agent, a trained model,
and offline replay. See the [Windows quick start](START-HERE.md) for the launcher,
experimental design, retraining commands, and interpretation of the benchmark.

**Can an autonomous AI agent improve health monitoring by combining a patient's medical history with real-time health data?**

This project builds a reproducible simulation environment and compares two monitoring systems on exactly the same patients, data streams and labelled events:

| | System A: Traditional | System B: Autonomous agent |
|---|---|---|
| Input | Real-time vitals only | Synthea medical record + real-time vitals + its own case memory |
| Detection | Fixed population thresholds (HR > 120, SpO2 < 90, ...) with short persistence | Deviation from a **personal baseline** (circadian- and activity-adjusted z-scores), persistence, CUSUM drift |
| Decision | Alarm on every crossing | Agent loop choosing `MONITOR`, `RECHECK`, `RETRIEVE`, `INVESTIGATE`, `ESCALATE` |
| Safety | n/a | Hard-coded life-threat rules that escalate independently of the policy |
| Policy | n/a | Deterministic rule policy (used for the large experiments) or **Claude** (`claude-opus-5-5`) |

All data is synthetic. Nothing here is a medical device or a clinical claim.

## Architecture

```mermaid
flowchart LR
    S[Synthea CSV<br/>1.2 GB, 1,211 patients] -->|Module 1: ingest<br/>pandas / PySpark| P[(SQLite<br/>patients, history_vitals)]
    P --> H[Module 2+3: Health State Engine<br/>physiology from record,<br/>labelled scenarios]
    H -->|1-min stream| Q[(Parquet<br/>4.3M minute records)]
    Q --> A[System A<br/>fixed thresholds]
    Q --> B[Module 4: Autonomous agent]
    P --> B
    B <-->|cases, decisions| M[(SQLite agent memory)]
    B <-->|RECHECK / INVESTIGATE| E[Patient environment]
    B -.optional.-> C[Claude API]
    A --> V[Module 5: Evaluation]
    B --> V
    V --> R[results/*.csv + figures]
    R --> D[Streamlit demo]
```

Agent loop for one case:

```
stream ─► features (causal) ─► safety rules ──────────────► ESCALATE
                          └──► triage trigger ─► open case
                                   policy ◄──── case file (vitals, z, trend, CUSUM, activity, data quality)
                                     │  RETRIEVE    → record summary, baseline, last 6 h, prior cases (memory)
                                     │  RECHECK     → fresh measurement (2 min)
                                     │  INVESTIGATE → patient check-in text (5 min)
                                     ▼
                              MONITOR(watch) / ESCALATE ─► stored in SQLite memory
```

## Data (3 Vs)

- **Volume**: 999 living adult patients (age 25–90) from Synthea, with 18 CSV tables (1.2 GB) and 36k clinic vital-sign readings. The simulation adds 999 patients × 3 days × 1,440 minutes = **4.3 M wearable records** (131 MB of Parquet) and 1,832 labelled events.
- **Velocity**: each patient produces one record per minute: HR, SpO2 and steps every minute, temperature every 5 min, blood pressure every 15 min. All agent features are causal, so the batch run behaves the same as minute-by-minute streaming. There is a test for this, and the dashboard replays it.
- **Variety**: structured diagnoses and medications, numeric vitals, time series, free-text patient check-ins, and JSON agent decision logs.

How the Synthea record shapes the simulated physiology:
- Clinic heart-rate and blood-pressure history set the resting levels.
- COPD lowers SpO2 to about 92%.
- Beta blockers lower heart rate and blunt its response to exercise.
- Atrial fibrillation increases heart-rate variability.
- Sleep apnea adds night-time SpO2 dips.

| Day 1 | Days 2–3 (evaluated) |
|---|---|
| Warm-up / calibration, no events | 0–3 benign events, plus one anomaly with p = 0.5 |

| Benign (should not alarm) | Anomalous (should alarm) |
|---|---|
| exercise, sleep deprivation, sensor artifacts, missing data | sudden tachycardia, acute hypoxemia, hypertensive episode, gradual deterioration (infection-like), **subtle personal deviation** (a shift that stays within population limits at rest) |

The patient check-in (`INVESTIGATE`) returns scenario-dependent text. Symptoms are reported with probability 0.4–0.8 depending on event type, there is a 10% non-response rate, and normal periods can return ambiguous answers such as "A bit tired but okay".

## Setup

Requirements: macOS or Linux, Python ≥ 3.10 (3.12 used), about 3 GB of disk space.

```bash
python3 -m venv .venv            # or: uv venv --python 3.12 .venv
.venv/bin/pip install -r requirements.txt
./scripts/generate_synthea.sh 1000 42    # downloads JDK 17 + Synthea jar into tools/ if needed; writes data/synthea/csv
```

To use the Claude policy, put your key in `.env` as `ANTHROPIC_KEY=...` (or set `ANTHROPIC_API_KEY`). You can override the model and effort with `HEALTHMON_MODEL` and `HEALTHMON_EFFORT`.

## Running

```bash
.venv/bin/python -m healthmon all --with-spark      # ingest → simulate → spark → main → sweep → ablation → coldstart → figures
.venv/bin/python -m healthmon llm --patients 50     # Claude vs rule policy on a stratified 50-patient subset (calls the API, cached)
.venv/bin/python -m healthmon figures
.venv/bin/streamlit run app/streamlit_app.py        # demo dashboard
.venv/bin/python -m pytest tests
```

Individual stages: `ingest`, `simulate [--days N --limit N]`, `main`, `sweep`, `ablation`, `coldstart`, `llm`, `spark [--compare]`, `figures`.

**Demo dashboard**
- *Live monitor*: pick a scenario and a patient, then replay the stream. You see vitals against the personal expected value, System A alarms, System B escalations, and the agent's case log with each action, its reasoning and its result. *Run agent on this patient now* runs the rule or Claude policy live.
- *Experiment results*: all metrics and figures.
- *Data & 3Vs*: dataset statistics and the Spark benchmark.

## Results (999 patients, 2 evaluated days each)

Headline metrics, from `results/main_metrics.csv`:

| Metric | A: thresholds | B: agent |
|---|---|---|
| Anomalous events detected | 80.6% | **99.6%** |
| Alarm precision | 31.9% | **97.0%** |
| False alarms per patient-day | 3.19 | **0.057** |
| Normal patients with any false alarm | 81.8% | **9.8%** |
| Median detection delay | 30 min | 28 min |
| Subtle personal deviations detected | 45.0% | **98.2%** |

Where the two systems differ:
- **Sudden tachycardia:** thresholds are faster (2 min vs 7 min), because the agent spends time confirming before it escalates.
- **Gradual deterioration:** the agent detects it about 3 hours earlier (161 min vs 332 min).

Further results:
- **Operating points** (`results/figures/operating_points.png`): no threshold setting comes close to the agent. Thresholds strict enough to match its false-alarm rate (0.06 per patient-day) detect only about 20% of events.
- **Ablation** (`results/figures/ablation.png`):
  - Personalization drives detection. With a population baseline, recall falls to 80% and the median delay doubles.
  - RECHECK/INVESTIGATE and case memory drive false-alarm reduction. Without them, false alarms rise to 0.70 and 0.23 per patient-day.
  - The trend (CUSUM) detector speeds up detection of gradual deterioration (161 vs 180 min) but adds some false alarms.
- **Cold start** (`results/figures/coldstart.png`): Synthea history matters when there is no personal data yet (recall 88% vs 80% at 0 h of warm-up). After a few hours of the patient's own data it adds little.
- **Claude policy** (`results/llm_metrics.csv`, `results/figures/llm_comparison.png`). This was run on a stratified subset of 50 patients (30 with an anomaly, 20 with only benign events), with Claude making every decision in the same agent loop.

  | 50-patient subset | A: thresholds | B: rule policy | B: Claude policy |
  |---|---|---|---|
  | Events detected | 73.3% | 100% | 100% |
  | Alarm precision | 35.3% | 99.1% | 89.3% |
  | False alarms per patient-day | 3.19 | 0.02 | 0.29 |
  | Median delay | 47 min | 26.5 min | 26.5 min |
  | Mean steps per case | – | 2.47 | 1.89 |

  - Claude matched the rule policy on detection and delay, and needed fewer actions per case.
  - Claude was more conservative. Its extra false alarms come from escalating repeated or stacked deviations, for example "fifth heart-rate deviation in 8 hours, now with rising BP". It also escalates large exertional rises in older cardiac patients, and it flagged every sleep-deprivation episode.
  - The rule policy was tuned on this simulator; Claude was given only a general task description.
  - Usage: 1,391 calls, 2.96 M input and 0.35 M output tokens on `claude-opus-5-5`. Responses are cached in `data/llm_cache.db`, so reruns are free and deterministic.
  - Server-side refusal fallbacks (`fallbacks: "default"`) are enabled on every call; none were triggered.
- **PySpark**: Spark and pandas results match within 4e-6. At this data size, pandas on one machine is faster than local Spark because of Spark's startup overhead (`results/spark_benchmark.json`).

### Limitations

- The data is fully synthetic. Event shapes, symptom reporting and patient answers are simulated, so the absolute numbers measure the simulated world, not clinical performance.
- The subtle-deviation class is defined by its personal nature, so it favours a personalized system by construction. The other anomaly classes and the threshold sweep are the fairer comparisons.
- The rule policy and the simulator were developed together. The Claude policy received only a general task description and no simulator details.

## Repository layout

```
healthmon/
  config.py          paths, constants, .env loading
  synthea.py         Module 1: Synthea → patient profiles
  db.py              SQLite schema, profile store, agent memory
  scenarios.py       event definitions and scheduling (labels)
  simulator.py       Modules 2+3: physiology + minute-level stream
  environment.py     RECHECK / INVESTIGATE responses for the agent
  monitors/
    threshold.py     System A
    features.py      personal baseline, causal features, safety rules
    policies.py      case file, rule policy
    llm.py           Claude policy (structured output, disk cache)
    agent.py         Module 4: autonomous agent loop
  evaluation.py      Module 5: metrics
  experiments.py     main / sweep / ablation / coldstart / llm
  spark_jobs.py      PySpark batch aggregation (+ pandas check)
  plots.py           figures
  pipeline.py        ingest + simulate (Parquet parts, parallel)
  cli.py             python -m healthmon ...
app/streamlit_app.py demo dashboard
scripts/generate_synthea.sh
tests/               pytest suite
results/             metrics CSVs and figures (generated)
data/, tools/, .venv/  generated / downloaded, git-ignored
```
