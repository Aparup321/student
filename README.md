# Student Performance Prediction & Academic Risk Analysis — SEC C

An end-to-end data-science project that predicts final examination marks, estimates each
student's probability of failing, assigns an academic risk level and segments the cohort into
**High Performing / Average / At-Risk** groups — with a Streamlit dashboard for mentors.

The repository is fully reproducible: it generates a realistic, deliberately messy SEC C cohort,
cleans it, runs the analysis, trains and tunes four model families, scores every student, writes a
Markdown report and serves an interactive dashboard.

---

## Results at a glance (current run)

| Deliverable | Result |
|---|---|
| Cohort | 412 students after cleaning (from 432 raw records) |
| Final-mark prediction | **R² = 0.87**, MAE = **3.5 marks**, RMSE = 4.4 |
| Pass/Fail detection | **ROC-AUC = 0.97**, out-of-fold recall = **91%** at the tuned threshold |
| Risk capture | **29 / 29** failing students flagged High or Medium; none missed in Low |
| Risk levels | 41 High · 101 Medium · 270 Low |
| Segments | 114 High Performing · 202 Average · 96 At-Risk |
| Strongest factors | Internal assessment, previous marks, assignment performance, study hours, attendance, backlogs |

> The bundled dataset is synthetic but calibrated to a realistic section distribution
> (mean ≈ 62, sd ≈ 13, fail rate ≈ 7%). Replace it with a real export using `--input`
> to analyse an actual cohort.

---

## Quick start

```bash
# 1. install
python -m pip install -r requirements.txt

# 2. run the full pipeline (data -> cleaning -> EDA -> models -> report)
python run_pipeline.py --regenerate

# 3. open the dashboard
streamlit run app/streamlit_app.py

# 4. optional: verify every artefact was produced
python verify_project.py
```

The pipeline finishes in about 20 seconds on a laptop and is deterministic
(`random_state = 42`).

---

## What the pipeline produces

```
data/raw/student_performance_raw.csv         original messy export
data/processed/student_performance_clean.csv clean, feature-engineered dataset
models/model_bundle.joblib                   deployable models + preprocessor
reports/PROJECT_REPORT.md                    full written report (auto-generated)
reports/figures/*.png                        21 publication-ready figures
reports/metrics/student_predictions.csv      every student: marks, fail %, risk, segment, action
reports/metrics/model_metrics.json           all metrics and tuning results
reports/metrics/cv_results.csv               5-fold cross-validation results
reports/metrics/feature_importance.csv       permutation importance
reports/metrics/segment_profiles.csv         segment averages
```

### Student-level outputs

`reports/metrics/student_predictions.csv` contains:

| Column | Meaning |
|---|---|
| `predicted_marks` | predicted final examination score (/100) |
| `fail_probability` | calibrated probability that the student fails |
| `predicted_status` | Pass / Fail at the tuned threshold |
| `risk_level` | Low / Medium / High |
| `segment` | High Performing / Average / At-Risk |
| `primary_risk_factor` | main reason the student was flagged |
| `recommended_action` | suggested intervention |
| `similar_peers` | nearest academic neighbours (KNN) |

---

## Method

```
COLLECT → PREPROCESS → ANALYSE → MODEL → OPTIMISE → SCORE → DISPLAY
```

1. **Collect** — student profile, attendance, study hours, prior marks, assignments, internal
   assessment, participation, context variables and final marks.
2. **Preprocess** — remove duplicates, normalise category spellings, parse `%`-suffixed numbers,
   reject impossible values (attendance 145%, previous marks 990), winsorise outliers with the IQR
   rule, impute medians/modes and engineer six features (study efficiency, engagement, assessment
   average, assessment gap, low-attendance flag, backlog flag).
3. **Analyse** — distributions, correlation matrix, regression plots, group tests (Welch t-tests,
   ANOVA) and effect sizes.
4. **Model**
   - **Linear / Ridge regression** → final marks; OLS, tuned Ridge and polynomial Ridge compared by
     5-fold CV.
   - **Logistic regression** → fail probability; L2 + class weights tuned, Platt-calibrated, with a
     recall-oriented (F2) decision threshold.
   - **KNN** → similar-student retrieval and an independent benchmark.
   - **K-Means** → three performance segments, ordered by mean final marks.
5. **Optimise** — `GridSearchCV`, stratified 5-fold CV, probability calibration and threshold
   tuning. The hold-out set is touched once, after tuning.
6. **Score** — combine predicted marks, calibrated fail probability and attendance into risk levels;
   attach the primary risk factor and intervention text.
7. **Display** — Streamlit dashboard with cohort overview, student explorer, live prediction,
   model diagnostics and segment analytics.

---

## Dashboard pages

| Page | What it shows |
|---|---|
| **Overview** | KPI cards, risk donut, segment sizes, key drivers, urgent list |
| **Student Explorer** | filterable table, per-student detail, peers, recommended action, CSV export |
| **Predict a Student** | live prediction from a profile form |
| **Model Performance** | metrics, confusion matrix, ROC/PR, learning curve, importance |
| **Segments** | segment profiles, PCA map, risk composition |
| **Data & Method** | cleaning log, methodology, downloads |

---

## Using a real dataset

Prepare a CSV with these columns:

```
student_id, name, gender, attendance_pct, study_hours_per_week, previous_marks,
assignment_score, internal_assessment, class_participation, extracurricular_hours,
sleep_hours, family_support, internet_access, part_time_job, past_backlogs,
final_exam_marks
```

Then run:

```bash
python run_pipeline.py --input data/raw/my_students.csv
```

Cleaning, feature engineering, model training, scoring and the report are all rebuilt
automatically. `student_id` and `name` are optional; the target `final_exam_marks` is required.

To score **new** students without retraining (e.g. next semester's intake):

```bash
python predict.py --input examples/new_students.csv
```

---

## Project structure

```
student/
├── run_pipeline.py            # one-command orchestration
├── predict.py                 # score new students with the saved bundle
├── verify_project.py          # smoke test for all deliverables
├── requirements.txt
├── README.md
├── app/
│   └── streamlit_app.py       # interactive dashboard
├── data/
│   ├── raw/                   # messy source export
│   └── processed/             # cleaned, engineered dataset
├── examples/
│   └── new_students.csv       # demo batch for predict.py
├── models/                    # serialised model bundle
├── notebooks/
│   └── 01_project_walkthrough.ipynb   # guided analysis notebook
├── reports/
│   ├── PROJECT_REPORT.md      # auto-generated report
│   ├── figures/               # 21 PNG figures
│   └── metrics/               # metrics, predictions, CV results
└── src/
    ├── config.py              # paths, feature lists, thresholds
    ├── data_collection.py     # cohort generation + real CSV loader
    ├── preprocessing.py       # cleaning, imputation, feature engineering
    ├── analysis.py            # statistics + EDA figures
    ├── models.py              # four model families + tuning + scoring
    ├── visualization.py       # diagnostics, segments, risk charts
    ├── report.py              # Markdown report builder
    ├── style.py               # shared plotting style
    └── utils.py
```

---

## Reproducibility

- All randomness is seeded (`random_state = 42`).
- The split is stratified on pass/fail, so the failing minority appears in both train and test.
- Every reported number comes from `reports/metrics/model_metrics.json`, which is regenerated by
  the pipeline — the report is not hand-edited.
- Delete `data/raw/student_performance_raw.csv` and run with `--regenerate` to rebuild the cohort
  from scratch.

---

## Limitations & ethics

- Synthetic data demonstrates the method; metrics on a real cohort will differ and must be
  re-validated before any deployment.
- Correlation is not causation. Attendance and study habits are predictive, but interventions
  should be evaluated properly (ideally with a control group).
- Predictions must be used to **offer support**, never to deny opportunities or label students
  permanently. Give students access to their data and a route to challenge errors.
- With a few hundred students, estimates carry meaningful uncertainty; fold-level standard
  deviations are reported alongside every score.

---

## License

MIT — free to adapt for coursework and institutional pilots.
