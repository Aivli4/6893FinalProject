# HealthMon | Patient Understanding

**EECS E6893 · Developing Autonomous Healthcare Models · December 2026**

This is the English Patient Understanding edition used in the final presentation. The active model is a personalized patient world model with a factorized state estimator, an action planner, and a tabular Q-learning correction. All patients, responses, review outcomes, and event labels are simulated. This research demo is not for clinical use.

## Windows quick start

Extract the entire ZIP into a writable folder. Double-click **Start-Demo.cmd** to regenerate the six-patient demo and open it in your browser. The Windows x64 Python runtime is included. No installation is required. **Train-and-Evaluate.cmd** retrains the model and replaces the local results before opening the updated demo.

## Open the demo

Open **[demo/index.html](demo/index.html)** in a browser after extracting the ZIP. The replay is self-contained and works offline. It shows six demonstration patients, separate from the benchmark. Choose a patient, move along the timeline, and inspect the current decision, competing hypotheses, similar training cases, and alternative actions. Turn on simulated event labels to compare decisions with simulated events.

For example, select demo-003 at minute 1901 (day 2, 07:41). A patient check-in is followed five minutes later by a report of no significant change. Estimated risk changes from 61.2% to 35.5%, and the policy resumes monitoring.

## Experiment

The project generates profiles and historical vital summaries in healthmon/research/data.py. A three-day simulator produces minute-indexed observations of heart rate, oxygen saturation, temperature, blood pressure, activity, and sleep. The first day establishes a baseline. Evaluation uses the next two days. No external patient records, API keys, or network services are needed for the experiment.

- 432 synthetic patients and 1,866,240 patient-minute rows
- 120 training patients and 56 validation patients
- 256 held-out patients across standard, shifted, compound, and novel cohorts (64 each)
- Seed 6893, four Q-learning epochs, epoch two selected by validation
- 151 labeled anomaly events over 512 monitored patient-days

| Method | Detected | Recall | False alerts per patient-day | Rechecks and check-ins per patient-day |
|---|---:|---:|---:|---:|
| Fixed thresholds | 133/151 | 88.1% | 7.277 | 0.00 |
| World model planner only | 144/151 | 95.4% | 0.318 | 7.28 |
| **World model agent** | **141/151** | **93.4%** | **0.258** | **3.44** |
| Agent without case retrieval | 141/151 | 93.4% | 0.246 | 3.33 |

In the novel cohort, median detection delay was 32 minutes for the agent versus 18 minutes for fixed thresholds, among events each detected. These are cohort-specific delays. The learned policy reduced requests compared with the planner at a cost of two percentage points of recall. Disabling retrieval did not reduce overall recall in this experiment.

## Implementation

- healthmon/profile.py and healthmon/research/data.py define synthetic patient profiles and cohorts.
- healthmon/simulator.py, scenarios.py, and research/composite.py generate signals and events.
- healthmon/monitors/features.py computes personal baselines, trends, missingness, and safety flags.
- healthmon/research/patient_model.py estimates coexisting physiological and contextual hypotheses.
- healthmon/research/world.py estimates transitions, predicts 15- and 60-minute risks, evaluates potential observations, and retrieves similar cases.
- healthmon/research/loop.py schedules monitoring, rechecks, check-ins, and human review. Simulated replies and delayed reviews inform later decisions. Safety rules can interrupt a wait.
- healthmon/research/study.py trains and scores policies. The fixed-threshold comparator uses healthmon/monitors/threshold.py.
- models/closed_loop.json.gz is the single runnable checkpoint. Training uses models/reference_coefficients.json, a fixed observation coefficient matrix extracted from the earlier checkpoint used in the original training procedure. It provides the reference risk term for calibration. The deployed checkpoint already contains those coefficients.
- [results/closed_loop_benchmark.json](results/closed_loop_benchmark.json) contains validation, test, forecasting, and state-estimation metrics. The four evaluated methods correspond to the presentation comparisons.
- app/research_dashboard.html is the rendering template. Open demo/index.html for the populated replay.

## Reproduce from source

With the bundled runtime, skip pip installation and use .\runtime\python.exe in place of python below.

Run from the extracted project root with Python 3.12. The supplied checkpoint can be evaluated without retraining. The verification script checks the default experiment against the saved results and should be run before changing any settings. Floating-point differences across platforms may affect an exact comparison.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p research_checks.py -v
python verify_benchmark.py
python -m healthmon demo-loop --patients 6
~~~

To retrain, run the following commands in a working copy. They replace the local checkpoint, benchmark, and generated replay. The README numbers refer to the distributed checkpoint.

~~~sh
python -m healthmon train-loop --seed 6893 --epochs 4
python -m healthmon demo-loop --patients 6
~~~
