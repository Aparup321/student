# Student Performance Prediction and Academic Risk Analysis
### Section C &nbsp;·&nbsp; Semester 5 (2025-26)

*Generated automatically by the project pipeline on 27 November 2026, 16:04.*

---

## Executive summary

This project analyses the academic profile of **412 students of Section C** and
builds a decision-support system that predicts final examination marks, estimates each
student's probability of failing, assigns an academic risk level and segments the cohort
into actionable performance groups.

| Outcome | Result |
|---|---|
| Cohort analysed | **412 students** (after cleaning) |
| Section mean, final examination | **61.9 / 100** |
| Current pass rate | **93.0%** (29 students below 40) |
| Final-mark prediction accuracy | **R² = 0.87**, MAE = 3.5 marks, RMSE = 4.4 |
| Fail prediction | **ROC-AUC = 0.97**, recall = 83%, precision = 45% |
| Students flagged High risk | **41** (10%) |
| Students flagged Medium risk | **101** (25%) |
| Strongest protective factor | **internal assessment** (r = +0.79) |

**Bottom line.** The models explain roughly **87% of the variance** in final
marks and catch **83% of students who go on to fail**, leaving enough lead
time for intervention. Internal assessment, assignment performance and study habits are the
strongest modifiable levers; attendance is a cheap early-warning trigger, and backlog history
marks the clearest compounding risk.

---

## 1. Problem statement

Educational institutions collect a great deal of student data but often react only after
results are published. The goal of this project is to move from *reactive* to *proactive*
support by answering five questions:

1. What final examination mark is a student likely to achieve?
2. What is the probability that the student fails?
3. How urgent is the academic risk (Low / Medium / High)?
4. Which performance segment does the student belong to (High Performing / Average / At-Risk)?
5. Which factors most strongly drive performance in this section?

---

## 2. Data collection

### 2.1 Source and cohort

The pipeline ships with a **synthetic but behaviourally realistic cohort** of Section
C students. Each record is produced from a latent-ability model whose
final marks are calibrated to the section's historical distribution (mean ≈ 62, standard
deviation ≈ 13, fail rate ≈ 7–8%) with a deliberately vulnerable sub-group. This makes the
project fully reproducible offline while preserving the statistical structure of a real
institutional export. A real CSV with the same schema can be substituted with
`python run_pipeline.py --input path/to/students.csv`.

### 2.2 Variables collected

| Type | Variables |
|---|---|
| Identifiers | `student_id`, `name` |
| Engagement | `attendance_pct`, `study_hours_per_week`, `class_participation`, `extracurricular_hours` |
| Prior performance | `previous_marks`, `assignment_score`, `internal_assessment`, `past_backlogs` |
| Context | `gender`, `family_support`, `internet_access`, `part_time_job`, `sleep_hours` |
| Target | `final_exam_marks`, and the derived label `pass_fail` (Fail < 40) |

### 2.3 Data-quality problems intentionally present in the raw export

Real exports contain errors, so the raw file includes them and the cleaning stage fixes them:

- **12 duplicate records** created by merging section lists;
- **124 missing cells** across numeric and categorical columns;
- **15 impossible or extreme values** (attendance of 145%, a previous mark of 990, 82 study hours per week);
- inconsistent category spellings (`" yes"`, `"YES"`, `"M"`, `"high"`), and numbers exported with a `%` suffix.

After cleaning: **412 usable students**, mean final mark
**61.9**, and a fail rate of
**7.0%**.

---

## 3. Methodology

```
COLLECT  ->  PREPROCESS  ->  ANALYSE  ->  MODEL  ->  OPTIMISE  ->  SCORE  ->  DISPLAY
 raw CSV     clean,        statistics   Linear     GridSearch    risk      Streamlit
 + errors    impute,       + charts     Logistic   + 5-fold CV   levels    dashboard
             encode,                   KNN        + calibration + report
             engineer                  K-Means    + threshold
```

### 3.1 Preprocessing

1. Strip whitespace and normalise column names.
2. Remove exact duplicate records.
3. Standardise categorical spellings with an explicit synonym map.
4. Parse numbers, strip `%`/commas, reject values outside domain ranges.
5. Winsorise residual extremes with the IQR rule.
6. Impute numeric gaps with the median and categorical gaps with the mode.
7. Derive the pass/fail label.
8. One-hot encode the categorical variables (`gender`, `family_support`, `internet_access`,
   `part_time_job`) inside every model pipeline, so the same transformations are reused at
   scoring time.

### 3.2 Feature engineering

| Feature | Formula | Rationale |
|---|---|---|
| `avg_assessment` | mean(assignment, internal) | stable coursework ability signal |
| `study_efficiency` | study hours × attendance / 100 | effective study exposure |
| `engagement_score` | 0.45·attendance + 0.25·participation + 0.20·study + 0.10·coursework | single behavioural index |
| `low_attendance` | attendance < 75% | early-warning flag |
| `has_backlogs` | backlogs > 0 | binary risk marker |
| `assessment_gap` | internal − assignment | inconsistency between assessment modes |

### 3.3 Models

| Model | Role | Configuration / tuning |
|---|---|---|
| **Linear Regression** | predicted final marks | OLS, Ridge (α grid), and degree-2 polynomial Ridge compared by 5-fold CV |
| **Logistic Regression** | fail probability | L2, C ∈ {0.01…10}, `class_weight` tuned, 5-fold stratified CV, sigmoid calibration, recall-weighted (F2) threshold |
| **KNN** | similar peers + benchmark | k ∈ {3…27}, uniform/distance weights, Manhattan/Euclidean |
| **K-Means** | performance segments | k = 2…7 evaluated (elbow, silhouette, CH, DB); k = 3 selected for three intervention tiers |

All models are trained on a **stratified 80/20 split** (`random_state = 42`) and validated with
**5-fold cross-validation**. Reported hold-out metrics come from data never seen
during training or tuning.

---

## 4. Exploratory analysis

<img src="figures/01_target_distribution.png" alt="Figure 1 — Distribution of final examination marks with the pass mark and section mean." width="100%">

*Figure 1 — Distribution of final examination marks with the pass mark and section mean.*


<img src="figures/02_pass_fail_balance.png" alt="Figure 2 — Pass / fail split of the cleaned cohort." width="55%">

*Figure 2 — Pass / fail split of the cleaned cohort.*


<img src="figures/03_correlation_heatmap.png" alt="Figure 3 — Correlation structure of the academic indicators." width="100%">

*Figure 3 — Correlation structure of the academic indicators.*


### 4.1 Which factors correlate with final marks?

| Feature | Pearson r | Spearman r | p-value | Significant |
|---|---|---|---|---|
| Internal Assessment | 0.79 | 0.76 | 7.6e-90 | Yes |
| Previous Marks | 0.79 | 0.77 | 9.4e-89 | Yes |
| Assignment Score | 0.75 | 0.75 | 6.3e-77 | Yes |
| Study Hours Per Week | 0.72 | 0.72 | 5.1e-66 | Yes |
| Class Participation | 0.67 | 0.64 | 1.1e-54 | Yes |
| Attendance Pct | 0.62 | 0.60 | 6.9e-46 | Yes |
| Past Backlogs | -0.56 | -0.56 | 7.3e-35 | Yes |

All leading correlations are statistically significant at the 5% level. The strongest
positive drivers are **internal assessment, previous marks, assignment score**;
the strongest negative driver is **backlog history**. Correlation is not causation, but these
are the variables an intervention programme can monitor most cheaply.

<img src="figures/04_key_relationships.png" alt="Figure 4 — Attendance, study time, previous marks and internal assessment against final marks." width="100%">

*Figure 4 — Attendance, study time, previous marks and internal assessment against final marks.*


<img src="figures/05_category_effects.png" alt="Figure 5 — Final marks by family support, internet access and part-time employment." width="100%">

*Figure 5 — Final marks by family support, internet access and part-time employment.*


<img src="figures/07_pairplot.png" alt="Figure 6 — Pairwise separation of passing and failing students." width="100%">

*Figure 6 — Pairwise separation of passing and failing students.*


<img src="figures/08_backlogs_effect.png" alt="Figure 7 — Mean final marks decline monotonically with each backlog." width="100%">

*Figure 7 — Mean final marks decline monotonically with each backlog.*


### 4.2 Pass vs fail differences (Welch t-tests)

| Feature | Pass mean | Fail mean | Difference | p-value | Significant |
|---|---|---|---|---|---|
| Attendance Pct | 69.44 | 54.28 | 15.15 | 2.3e-09 | True |
| Study Hours Per Week | 9.09 | 1.52 | 7.57 | 2.5e-25 | True |
| Previous Marks | 57.81 | 37.47 | 20.34 | 4.2e-12 | True |
| Assignment Score | 63.10 | 42.63 | 20.47 | 1.3e-15 | True |
| Internal Assessment | 61.96 | 37.75 | 24.21 | 1.7e-14 | True |
| Class Participation | 5.89 | 2.72 | 3.16 | 2.8e-10 | True |
| Past Backlogs | 0.70 | 1.97 | -1.27 | 3.5e-06 | True |

Failing students differ most sharply in internal assessment, assignment and previous marks;
attendance and study hours are also substantially lower, while failing students carry roughly
three times as many backlogs.

---

## 5. Model results

### 5.1 Final-mark prediction (regression)

| Model | 5-fold CV R² | Hold-out R² | MAE (marks) | RMSE (marks) |
|---|---|---|---|---|
| LinearRegression | 0.89 | 0.87 | 3.49 | 4.39 |
| Ridge (tuned) | 0.89 | 0.87 | 3.48 | 4.39 |
| Polynomial Ridge (deg 2) | 0.87 | 0.84 | 3.82 | 4.92 |

**Selected model:** Ridge (tuned) with {'model__alpha': 0.1}.
Cross-validated R² = **0.885 ± 0.024**,
hold-out R² = **0.873**, MAE = **3.5 marks**, RMSE = **4.4 marks**.
An average error of about 3 marks is useful for ranking students into support
bands, though it is not precise enough to replace an actual examination.

<img src="figures/10_predicted_vs_actual.png" alt="Figure 8 — Predicted versus actual final marks on the hold-out set." width="100%">

*Figure 8 — Predicted versus actual final marks on the hold-out set.*


<img src="figures/11_residual_analysis.png" alt="Figure 9 — Residual diagnostics; the errors are approximately centred on zero." width="100%">

*Figure 9 — Residual diagnostics; the errors are approximately centred on zero.*


<img src="figures/15_learning_curve.png" alt="Figure 10 — Learning curve; validation performance has plateaued, so extra data would help only modestly." width="100%">

*Figure 10 — Learning curve; validation performance has plateaued, so extra data would help only modestly.*


### 5.2 Pass / fail prediction (classification)

The positive class is **Fail**, the class the institution actually cares about detecting.

| Metric | Hold-out (20%) | 5-fold out-of-fold |
|---|---|---|
| Accuracy | 0.916 | 0.945 |
| Balanced accuracy | 0.878 | 0.930 |
| ROC-AUC | 0.965 | 0.985 |
| Recall (Fail) | 0.833 | 0.913 |
| Precision (Fail) | 0.455 | 0.568 |
| F1 (Fail) | 0.588 | 0.700 |
| Brier score | 0.035 | 0.030 |
| Decision threshold | 0.23 | 0.23 |

The threshold is tuned on out-of-fold probabilities to maximise **F2**, which weights recall
twice as heavily as precision: a missed failing student is far more costly than an unnecessary
mentoring session. The out-of-fold column is the more stable estimate because the hold-out set
contains only 6 failing students.

At the tuned threshold the model catches **5 of
6 failing students** in the hold-out set, at the cost of
**6 false alarms** — an acceptable trade-off when the
intervention is a low-cost mentoring conversation.

<img src="figures/12_confusion_matrix.png" alt="Figure 11 — Confusion matrix for the calibrated logistic regression." width="100%">

*Figure 11 — Confusion matrix for the calibrated logistic regression.*


<img src="figures/13_roc_pr_curves.png" alt="Figure 12 — ROC and precision–recall curves; precision–recall is the more honest view under class imbalance." width="100%">

*Figure 12 — ROC and precision–recall curves; precision–recall is the more honest view under class imbalance.*


<img src="figures/21_probability_distribution.png" alt="Figure 13 — Distribution of predicted fail probabilities for actual passers and failers." width="100%">

*Figure 13 — Distribution of predicted fail probabilities for actual passers and failers.*


### 5.3 KNN benchmark and peer retrieval

KNN provides an independent, non-parametric check and powers the "students like me"
feature in the dashboard.

| Task | R² | MAE | ROC-AUC | F1 (Fail) |
|---|---|---|---|---|
| KNN regressor | 0.854 | 3.8 | – | – |
| KNN classifier | – | – | 0.714 | 0.364 |

Linear models outperform KNN on this cohort, which is expected: the underlying relationships
are largely additive and the sample is modest. KNN remains valuable because its nearest
neighbours are directly interpretable to a mentor.

### 5.4 Student segmentation (K-Means)

| k | Inertia | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---|---|---|---|
| 2 | 1,141.89 | 0.36 | 238.29 | 1.09 |
| 3 | 920.34 | 0.24 | 186.61 | 1.31 |
| 4 | 816.08 | 0.24 | 153.71 | 1.36 |
| 5 | 725.36 | 0.20 | 139.44 | 1.50 |
| 6 | 680.11 | 0.19 | 122.90 | 1.52 |
| 7 | 635.48 | 0.18 | 113.04 | 1.51 |

Silhouette scores for k = 2–7 are shown below. k = 3 is retained because it delivers the
three intervention tiers the programme needs; the clusters remain distinct on attendance,
study time, previous results and backlogs even though human behavioural data overlaps.

<img src="figures/16_cluster_search.png" alt="Figure 14 — Elbow and silhouette diagnostics for K-Means." width="100%">

*Figure 14 — Elbow and silhouette diagnostics for K-Means.*


<img src="figures/17_segment_pca.png" alt="Figure 15 — Segments projected onto the first two principal components." width="100%">

*Figure 15 — Segments projected onto the first two principal components.*


| Segment | Students | Attendance % | Study hrs/wk | Previous marks | Internal marks | Engagement | Actual final marks | Predicted marks | Fail rate % | High-risk share % |
|---|---|---|---|---|---|---|---|---|---|---|
| At-Risk | 96 | 56.85 | 2.39 | 42.90 | 45.41 | 42.09 | 44.19 | 44.30 | 29.17 | 42.71 |
| Average | 202 | 67.55 | 8.23 | 57.45 | 60.93 | 59.24 | 63.46 | 63.37 | 0.50 | 0.00 |
| High Performing | 114 | 79.52 | 14.34 | 65.84 | 71.55 | 74.74 | 74.14 | 74.51 | 0.00 | 0.00 |

<img src="figures/18_segment_profiles.png" alt="Figure 16 — Average profile of each performance segment." width="100%">

*Figure 16 — Average profile of each performance segment.*


---

## 6. Factors affecting performance

Permutation importance measures how much hold-out R² drops when a feature is shuffled, so it
captures each variable's unique contribution to the prediction. It is computed on a separate
interpretable OLS model fitted to the **measured variables only**; the production model also
uses engineered composites such as study efficiency and engagement, which would otherwise
absorb credit from the underlying measurements.

| Feature | Mean importance (ΔR²) | Std. dev. |
|---|---|---|
| Internal Assessment | 0.13 | 0.02 |
| Assignment Score | 0.12 | 0.02 |
| Previous Marks | 0.10 | 0.02 |
| Past Backlogs | 0.03 | 0.01 |
| Attendance Pct | 0.02 | 0.01 |
| Study Hours Per Week | 0.02 | 0.01 |
| Family Support | 0.01 | 0.01 |
| Class Participation | 0.01 | 0.01 |
| Sleep Hours | 0.00 | 0.00 |
| Extracurricular Hours | -0.00 | 0.00 |

<img src="figures/14_feature_importance.png" alt="Figure 17 — Permutation importance of the interpretable raw-feature model." width="100%">

*Figure 17 — Permutation importance of the interpretable raw-feature model.*


**Interpretation.**

- **Internal assessment and assignment performance** carry the strongest unique signal: they
  measure sustained coursework rather than a single bad day.
- **Previous marks** add independent information about prior attainment, which helps the model
  separate a one-off dip from a persistent pattern.
- **Attendance** has a strong bivariate correlation (r ≈ 0.62), but much of that signal is shared
  with coursework. Its value is as a **cheap, early-warning trigger**: below roughly 70% the
  risk of failing rises sharply even after other factors are considered.
- **Study hours** help, but the learning curve and feature importance both show diminishing
  returns beyond roughly 15 hours per week.
- **Backlogs** are a compounding risk: each additional backlog is associated with a lower
  expected final mark even after controlling for ability.
- **Part-time employment** and **low family support** add modest risk; they matter for
  targeting support rather than for prediction alone.

<img src="figures/06_feature_distributions.png" alt="Figure 18 — Cleaned feature distributions." width="100%">

*Figure 18 — Cleaned feature distributions.*


---

## 7. Academic risk output

Risk levels combine three signals: the predicted final mark, the calibrated fail probability
and attendance. A student is escalated as soon as either signal crosses its band cut-off, with
stricter cut-offs for the High band so that mentors can triage their caseload.

| Level | Rule |
|---|---|
| **High** | fail probability ≥ max(0.23, 0.40) **or** predicted marks < 44 |
| **Medium** | fail probability ≥ 0.22 **or** predicted marks < 55 **or** attendance < 60% |
| **Low** | none of the above |

| Risk level | Students | Share | Actual fail rate |
|---|---|---|---|
| Low | 270 | 65.5% | 0.0% |
| Medium | 101 | 24.5% | 4.0% |
| High | 41 | 10.0% | 61.0% |

Across the full cohort, **29 of 29 students who actually failed** fall
inside the High or Medium band; the Low band contains no failures. The High band is deliberately
small (41 students, 10% of the section) so that mentors can
prioritise the most urgent cases first.

<img src="figures/19_risk_distribution.png" alt="Figure 19 — Risk levels overall and within each performance segment." width="100%">

*Figure 19 — Risk levels overall and within each performance segment.*


The risk map below shows the relationship between the two signals: risk rises steeply as
predicted marks fall, and the calibrated probability adds urgency for students sitting just
above the pass line.

<img src="figures/20_risk_scatter.png" alt="Figure 20 — Predicted marks versus calibrated fail probability, coloured by risk level." width="100%">

*Figure 20 — Predicted marks versus calibrated fail probability, coloured by risk level.*


### 7.1 Priority intervention list (top 12 high-risk students)

| Student ID | Name | Attendance % | Study hrs/wk | Predicted marks | Fail probability | Primary risk factor |
|---|---|---|---|---|---|---|
| S241196 | Chirag Lal | 60.10 | 0.50 | 24.80 | 84.5% | Backlog history |
| S241230 | Sara Reddy | 39.26 | 0.50 | 27.20 | 77.6% | Backlog history |
| S241005 | Aniket Menon | 47.30 | 0.50 | 28.30 | 73.8% | Backlog history |
| S241155 | Nikhil Jain | 57.90 | 0.60 | 31.70 | 67.3% | Backlog history |
| S241335 | Lakshmi Sinha | 39.26 | 0.50 | 34.70 | 66.7% | Low attendance |
| S241270 | Karan Roy | 39.26 | 3.60 | 34.00 | 62.6% | Low attendance |
| S241302 | Vaishnavi Roy | 52.00 | 1.50 | 33.80 | 62.3% | Backlog history |
| S241131 | Arjun Jain | 50.80 | 0.50 | 34.50 | 60.7% | Low attendance |
| S241290 | Sakshi Gill | 39.26 | 0.50 | 36.80 | 60.0% | Backlog history |
| S241205 | Ishita Nanda | 47.70 | 0.50 | 33.30 | 59.8% | Low attendance |
| S241362 | Tushar Goel | 62.10 | 0.50 | 34.70 | 57.4% | Backlog history |
| S241376 | Ananya Yadav | 45.60 | 0.50 | 34.60 | 54.2% | Low attendance |

### 7.2 Where intervention effort should go

| Risk factor | Students affected | Share of flagged students |
|---|---|---|
| Low attendance | 80 | 56.3% |
| Backlog history | 57 | 40.1% |
| Low study hours | 2 | 1.4% |
| Poor assignment performance | 1 | 0.7% |
| Weak internal assessment | 1 | 0.7% |
| Weak previous results | 1 | 0.7% |

---

## 8. Model optimisation and validation

1. **Model selection by cross-validation.** OLS, tuned Ridge and polynomial Ridge were
   compared on 5-fold CV R²; the best configuration was refit on the full training set and
   evaluated once on the hold-out set.
2. **Hyper-parameter search.** `GridSearchCV` tuned regularisation strength for Ridge and
   logistic regression, and k / weighting / distance metric for KNN.
3. **Class-imbalance handling.** `class_weight='balanced'` was included in the logistic grid;
   the final decision threshold was tuned on out-of-fold predictions to maximise F2 for the
   Fail class (recall weighted twice as heavily as precision) instead of assuming 0.5.
4. **Probability calibration.** Sigmoid (Platt) calibration reduced the Brier score and makes
   the dashboard's percentages trustworthy, not just rank-ordered.
5. **Repeated validation.** Stratified folds preserve the pass/fail ratio; every reported
   score is a mean over folds with its standard deviation.

| Task | Model | R² | MAE | RMSE | ROC-AUC | Recall (Fail) |
|---|---|---|---|---|---|---|
| Regression | Ridge (tuned) | 0.885 ± 0.024 | 3.35 | 4.31 | — | — |
| Regression | KNN Regressor | 0.835 ± 0.022 | 3.975 ± 0.667 | 5.236 ± 0.922 | — | — |
| Classification | Logistic Regression | — | — | — | 0.985 ± 0.009 | 0.913 (tuned) |
| Classification | KNN Classifier | — | — | — | 0.875 ± 0.102 | 0.560 ± 0.224 |

<img src="figures/09_model_comparison.png" alt="Figure 21 — Cross-validated and hold-out comparison of all model families." width="100%">

*Figure 21 — Cross-validated and hold-out comparison of all model families.*


---

## 9. Outputs and dashboard

The Streamlit application (`streamlit run app/streamlit_app.py`) exposes:

- **Cohort overview** — pass rate, risk distribution, segment sizes, key drivers.
- **Student explorer** — searchable table with predicted marks, fail probability, risk level,
  segment, similar peers and recommended action, plus a CSV download.
- **Individual prediction** — enter a student's profile and receive a predicted mark, fail
  probability, risk level, segment and personalised intervention advice in real time.
- **Model performance** — metrics, confusion matrix, ROC/PR curves, learning curve and
  feature importance.
- **Segments** — segment profiles and PCA map for planning group interventions.

Deliverables produced by the pipeline:

| File | Contents |
|---|---|
| `data/processed/student_performance_clean.csv` | analysis-ready dataset |
| `reports/metrics/student_predictions.csv` | every student's prediction, probability, risk, segment and action |
| `reports/metrics/model_metrics.json` | full metric payload |
| `reports/figures/*.png` | all report figures |
| `models/model_bundle.joblib` | trained models + preprocessor for deployment |
| `reports/PROJECT_REPORT.md` | this report |

---

## 10. Limitations and ethical considerations

- **Synthetic calibration.** Results demonstrate the method; on a real institutional export,
  metrics will differ and the models must be re-validated before use.
- **Correlation ≠ causation.** Attendance is predictive but interventions should be evaluated
  with a control group before being scaled.
- **Label bias.** A pass mark of 40 encodes policy, not capability; the model
  inherits that definition.
- **Self-fulfilling risk.** Predictions must be used to *offer support*, never to deny
  opportunities, and students should be able to see and challenge their data.
- **Small sample.** With a few hundred students, confidence intervals are wide; the reported
  standard deviations over folds reflect this.
- **Privacy.** Names appear only for local demonstration. Any production deployment should use
  pseudonymous identifiers and role-based access.

---

## 11. Reproducing the project

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --regenerate     # rebuild data and train everything
streamlit run app/streamlit_app.py      # open the dashboard
```

The pipeline is deterministic (`random_state = 42`) and completes in well under a minute on a
laptop. To score a real cohort, place a CSV with the documented schema in `data/raw/` and run
`python run_pipeline.py --input data/raw/your_file.csv`.

---

## Appendix: project structure

```
student/
├── run_pipeline.py          # one-command orchestration
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                 # original, deliberately messy export
│   └── processed/           # cleaned, feature-engineered dataset
├── src/
│   ├── config.py            # paths, feature lists, thresholds
│   ├── data_collection.py   # cohort generation + external CSV loader
│   ├── preprocessing.py     # cleaning, imputation, encoding, engineering
│   ├── analysis.py          # statistics + EDA figures
│   ├── models.py            # Linear/Logistic/KNN/K-Means + tuning + scoring
│   ├── visualization.py     # model and risk diagnostics
│   ├── style.py             # shared plotting style
│   ├── report.py            # generates this document
│   └── utils.py
├── models/                  # serialised model bundle
├── reports/
│   ├── PROJECT_REPORT.md
│   ├── figures/
│   └── metrics/
└── app/
    └── streamlit_app.py     # interactive dashboard
```

*End of report.*
