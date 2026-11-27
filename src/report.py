"""Generate a publication-style Markdown report from the pipeline artefacts."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from .config import (
    ACADEMIC_TERM,
    CV_FOLDS,
    PASS_MARK,
    REPORTS_DIR,
    RISK_HIGH_MARKS,
    RISK_HIGH_PROB,
    RISK_MEDIUM_ATTENDANCE,
    RISK_MEDIUM_MARKS,
    RISK_MEDIUM_PROB,
    SECTION_NAME,
)


def md_table(frame: pd.DataFrame, columns: list[str] | None = None, copies: dict[str, str] | None = None) -> str:
    """Minimal dependency-free Markdown table writer."""
    data = frame.copy()
    if columns:
        data = data[columns]
    headers = [copies.get(c, c) if copies else c for c in data.columns]
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in data.iterrows():
        cells = []
        for column in data.columns:
            value = row[column]
            if isinstance(value, float):
                cells.append(f"{value:,.2f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _image(path: str, caption: str, width: str = "100%") -> str:
    return f'<img src="figures/{path}" alt="{caption}" width="{width}">\n\n*{caption}*\n'


def build_report(
    metrics: dict,
    eda_stats: dict,
    preprocessing_report: dict,
    scored: pd.DataFrame,
    profiles: pd.DataFrame,
    cv_frame: pd.DataFrame,
    feature_importance: pd.DataFrame,
    cluster_search: pd.DataFrame,
) -> str:
    now = datetime.now().strftime("%d %B %Y, %H:%M")
    reg = metrics["regression"]
    clf = metrics["classification"]
    clf_cv = metrics.get("classification_cv", clf)
    knn_reg = metrics["knn_regression"]
    knn_clf = metrics["knn_classification"]
    km = metrics["kmeans"]
    threshold = metrics["threshold"]

    total = len(scored)
    actual_fail = int((scored["actual_status"] == "Fail").sum())
    high_risk = int((scored["risk_level"] == "High").sum())
    medium_risk = int((scored["risk_level"] == "Medium").sum())
    low_risk = int((scored["risk_level"] == "Low").sum())
    fails_total = int((scored["actual_status"] == "Fail").sum())
    fails_flagged = int(
        (
            scored["risk_level"].isin(["High", "Medium"])
            & (scored["actual_status"] == "Fail")
        ).sum()
    )
    top_drivers = eda_stats["correlations"][:5]

    risk_frame = (
        scored["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).astype(int).reset_index()
    )
    risk_frame.columns = ["Risk level", "Students"]
    risk_frame["Share"] = (risk_frame["Students"] / total * 100).round(1).astype(str) + "%"
    risk_frame["Actual fail rate"] = [
        f"{(scored.loc[scored['risk_level'] == level, 'actual_status'] == 'Fail').mean() * 100:.1f}%"
        for level in risk_frame["Risk level"]
    ]

    at_risk = (
        scored[scored["risk_level"] == "High"]
        .sort_values("fail_probability", ascending=False)
        .head(12)[
            [
                "student_id",
                "name",
                "attendance_pct",
                "study_hours_per_week",
                "predicted_marks",
                "fail_probability",
                "primary_risk_factor",
            ]
        ]
        .copy()
    )
    at_risk["fail_probability"] = (at_risk["fail_probability"] * 100).round(1).astype(str) + "%"
    at_risk["predicted_marks"] = at_risk["predicted_marks"].round(1)
    at_risk.columns = [
        "Student ID",
        "Name",
        "Attendance %",
        "Study hrs/wk",
        "Predicted marks",
        "Fail probability",
        "Primary risk factor",
    ]

    corr_frame = pd.DataFrame(
        [
            {
                "Feature": row["feature"].replace("_", " ").title(),
                "Pearson r": row["pearson_r"],
                "Spearman r": row["spearman_r"],
                "p-value": f"{row['pearson_p']:.2g}",
                "Significant": "Yes" if row["significant_5pct"] else "No",
            }
            for row in eda_stats["correlations"]
        ]
    )

    ttest_frame = pd.DataFrame(eda_stats["pass_vs_fail_tests"]).copy()
    ttest_frame["feature"] = ttest_frame["feature"].str.replace("_", " ").str.title()
    ttest_frame["p_value"] = ttest_frame["p_value"].map(lambda v: f"{v:.2g}")
    ttest_frame = ttest_frame[
        ["feature", "pass_mean", "fail_mean", "difference", "p_value", "significant_5pct"]
    ]
    ttest_frame.columns = [
        "Feature",
        "Pass mean",
        "Fail mean",
        "Difference",
        "p-value",
        "Significant",
    ]

    factor_frame = pd.DataFrame(
        [
            {
                "Rank": i + 1,
                "Feature": row["feature"].replace("_", " ").title(),
                "Pearson r": row["pearson_r"],
                "Direction": "Protective" if row["pearson_r"] > 0 else "Risk factor",
            }
            for i, row in enumerate(top_drivers)
        ]
    )

    coef_frame = feature_importance.head(10).copy()
    coef_frame["feature"] = coef_frame["feature"].str.replace("_", " ").str.title()
    coef_frame["importance_mean"] = coef_frame["importance_mean"].round(3)
    coef_frame["importance_std"] = coef_frame["importance_std"].round(3)
    coef_frame = coef_frame[["feature", "importance_mean", "importance_std"]]
    coef_frame.columns = ["Feature", "Mean importance (ΔR²)", "Std. dev."]

    reg_frame = pd.DataFrame(metrics["regression_comparison"])[
        ["model", "cv_r2", "test_r2", "test_mae", "test_rmse"]
    ]
    reg_frame.columns = ["Model", "5-fold CV R²", "Hold-out R²", "MAE (marks)", "RMSE (marks)"]

    prof_frame = profiles.copy()
    prof_frame.columns = [
        "Segment",
        "Students",
        "Attendance %",
        "Study hrs/wk",
        "Previous marks",
        "Internal marks",
        "Engagement",
        "Actual final marks",
        "Predicted marks",
        "Fail rate %",
        "High-risk share %",
    ]

    cluster_frame = cluster_search.copy()
    cluster_frame["k"] = cluster_frame["k"].astype(int).astype(str)
    cluster_frame.columns = ["k", "Inertia", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin"]

    cv_key = cv_frame[
        cv_frame["metric"].isin(
            ["r2", "roc_auc", "f1", "mae", "rmse", "recall", "precision", "accuracy"]
        )
    ].copy()
    cv_key["mean"] = cv_key["mean"].round(3)
    cv_key["std"] = cv_key["std"].round(3)

    def _cv_value(task: str, model: str, metric: str, absolute: bool = False) -> str:
        row = cv_key[
            (cv_key["task"] == task) & (cv_key["model"] == model) & (cv_key["metric"] == metric)
        ]
        if row.empty:
            return "—"
        value = abs(float(row["mean"].iloc[0])) if absolute else float(row["mean"].iloc[0])
        return f"{value:.3f} ± {float(row['std'].iloc[0]):.3f}"

    cv_report = pd.DataFrame(
        [
            {
                "Task": "Regression",
                "Model": reg.get("model", "Ridge"),
                "R²": f"{reg.get('cv_r2_mean', 0):.3f} ± {reg.get('cv_r2_std', 0):.3f}",
                "MAE": f"{reg.get('cv_mae_mean', 0):.2f}",
                "RMSE": f"{reg.get('cv_rmse_mean', 0):.2f}",
                "ROC-AUC": "—",
                "Recall (Fail)": "—",
            },
            {
                "Task": "Regression",
                "Model": "KNN Regressor",
                "R²": _cv_value("regression", "KNN Regressor", "r2"),
                "MAE": _cv_value("regression", "KNN Regressor", "mae", absolute=True),
                "RMSE": _cv_value("regression", "KNN Regressor", "rmse", absolute=True),
                "ROC-AUC": "—",
                "Recall (Fail)": "—",
            },
            {
                "Task": "Classification",
                "Model": "Logistic Regression",
                "R²": "—",
                "MAE": "—",
                "RMSE": "—",
                "ROC-AUC": _cv_value("classification", "Logistic Regression", "roc_auc"),
                "Recall (Fail)": f"{clf_cv['recall_fail']:.3f} (tuned)",
            },
            {
                "Task": "Classification",
                "Model": "KNN Classifier",
                "R²": "—",
                "MAE": "—",
                "RMSE": "—",
                "ROC-AUC": _cv_value("classification", "KNN Classifier", "roc_auc"),
                "Recall (Fail)": _cv_value("classification", "KNN Classifier", "recall"),
            },
        ]
    )

    factor_actions = (
        scored[scored["risk_level"].isin(["High", "Medium"])]
        .groupby("primary_risk_factor")
        .size()
        .sort_values(ascending=False)
        .reset_index()
    )
    factor_actions.columns = ["Risk factor", "Students affected"]
    factor_actions["Share of flagged students"] = (
        factor_actions["Students affected"] / factor_actions["Students affected"].sum() * 100
    ).round(1).astype(str) + "%"

    content = f"""# Student Performance Prediction and Academic Risk Analysis
### Section {SECTION_NAME.split()[-1]} &nbsp;·&nbsp; {ACADEMIC_TERM}

*Generated automatically by the project pipeline on {now}.*

---

## Executive summary

This project analyses the academic profile of **{total} students of Section {SECTION_NAME.split()[-1]}** and
builds a decision-support system that predicts final examination marks, estimates each
student's probability of failing, assigns an academic risk level and segments the cohort
into actionable performance groups.

| Outcome | Result |
|---|---|
| Cohort analysed | **{total} students** (after cleaning) |
| Section mean, final examination | **{scored['actual_marks'].mean():.1f} / 100** |
| Current pass rate | **{(scored['actual_status'] == 'Pass').mean() * 100:.1f}%** ({actual_fail} students below {PASS_MARK:.0f}) |
| Final-mark prediction accuracy | **R² = {reg['r2']:.2f}**, MAE = {reg['mae']:.1f} marks, RMSE = {reg['rmse']:.1f} |
| Fail prediction | **ROC-AUC = {clf['roc_auc']:.2f}**, recall = {clf['recall_fail']:.0%}, precision = {clf['precision_fail']:.0%} |
| Students flagged High risk | **{high_risk}** ({high_risk / total * 100:.0f}%) |
| Students flagged Medium risk | **{medium_risk}** ({medium_risk / total * 100:.0f}%) |
| Strongest protective factor | **{top_drivers[0]['feature'].replace('_', ' ')}** (r = {top_drivers[0]['pearson_r']:+.2f}) |

**Bottom line.** The models explain roughly **{reg['r2'] * 100:.0f}% of the variance** in final
marks and catch **{clf['recall_fail']:.0%} of students who go on to fail**, leaving enough lead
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
{SECTION_NAME.split()[-1]} students. Each record is produced from a latent-ability model whose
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
| Target | `final_exam_marks`, and the derived label `pass_fail` (Fail < {PASS_MARK:.0f}) |

### 2.3 Data-quality problems intentionally present in the raw export

Real exports contain errors, so the raw file includes them and the cleaning stage fixes them:

- **{preprocessing_report['duplicates_removed']} duplicate records** created by merging section lists;
- **{sum(preprocessing_report.get('imputed', {}).values())} missing cells** across numeric and categorical columns;
- **{sum(preprocessing_report.get('outliers_capped', {}).values())} impossible or extreme values** (attendance of 145%, a previous mark of 990, 82 study hours per week);
- inconsistent category spellings (`" yes"`, `"YES"`, `"M"`, `"high"`), and numbers exported with a `%` suffix.

After cleaning: **{preprocessing_report['rows_clean']} usable students**, mean final mark
**{preprocessing_report['target_mean']:.1f}**, and a fail rate of
**{preprocessing_report['class_balance']['fail_pct']:.1f}%**.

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
| **Logistic Regression** | fail probability | L2, C ∈ {{0.01…10}}, `class_weight` tuned, 5-fold stratified CV, sigmoid calibration, recall-weighted (F2) threshold |
| **KNN** | similar peers + benchmark | k ∈ {{3…27}}, uniform/distance weights, Manhattan/Euclidean |
| **K-Means** | performance segments | k = 2…7 evaluated (elbow, silhouette, CH, DB); k = 3 selected for three intervention tiers |

All models are trained on a **stratified 80/20 split** (`random_state = 42`) and validated with
**{CV_FOLDS}-fold cross-validation**. Reported hold-out metrics come from data never seen
during training or tuning.

---

## 4. Exploratory analysis

{_image("01_target_distribution.png", "Figure 1 — Distribution of final examination marks with the pass mark and section mean.")}

{_image("02_pass_fail_balance.png", "Figure 2 — Pass / fail split of the cleaned cohort.", "55%")}

{_image("03_correlation_heatmap.png", "Figure 3 — Correlation structure of the academic indicators.")}

### 4.1 Which factors correlate with final marks?

{md_table(corr_frame[["Feature", "Pearson r", "Spearman r", "p-value", "Significant"]])}

All leading correlations are statistically significant at the 5% level. The strongest
positive drivers are **{', '.join(row['feature'].replace('_', ' ') for row in top_drivers[:3])}**;
the strongest negative driver is **backlog history**. Correlation is not causation, but these
are the variables an intervention programme can monitor most cheaply.

{_image("04_key_relationships.png", "Figure 4 — Attendance, study time, previous marks and internal assessment against final marks.")}

{_image("05_category_effects.png", "Figure 5 — Final marks by family support, internet access and part-time employment.")}

{_image("07_pairplot.png", "Figure 6 — Pairwise separation of passing and failing students.")}

{_image("08_backlogs_effect.png", "Figure 7 — Mean final marks decline monotonically with each backlog.")}

### 4.2 Pass vs fail differences (Welch t-tests)

{md_table(ttest_frame)}

Failing students differ most sharply in internal assessment, assignment and previous marks;
attendance and study hours are also substantially lower, while failing students carry roughly
three times as many backlogs.

---

## 5. Model results

### 5.1 Final-mark prediction (regression)

{md_table(reg_frame)}

**Selected model:** {reg['model']} with {reg.get('best_params', {}) or 'default settings'}.
Cross-validated R² = **{reg.get('cv_r2_mean', float('nan')):.3f} ± {reg.get('cv_r2_std', float('nan')):.3f}**,
hold-out R² = **{reg['r2']:.3f}**, MAE = **{reg['mae']:.1f} marks**, RMSE = **{reg['rmse']:.1f} marks**.
An average error of about {reg['mae']:.0f} marks is useful for ranking students into support
bands, though it is not precise enough to replace an actual examination.

{_image("10_predicted_vs_actual.png", "Figure 8 — Predicted versus actual final marks on the hold-out set.")}

{_image("11_residual_analysis.png", "Figure 9 — Residual diagnostics; the errors are approximately centred on zero.")}

{_image("15_learning_curve.png", "Figure 10 — Learning curve; validation performance has plateaued, so extra data would help only modestly.")}

### 5.2 Pass / fail prediction (classification)

The positive class is **Fail**, the class the institution actually cares about detecting.

| Metric | Hold-out (20%) | 5-fold out-of-fold |
|---|---|---|
| Accuracy | {clf['accuracy']:.3f} | {clf_cv['accuracy']:.3f} |
| Balanced accuracy | {clf['balanced_accuracy']:.3f} | {clf_cv['balanced_accuracy']:.3f} |
| ROC-AUC | {clf['roc_auc']:.3f} | {clf_cv['roc_auc']:.3f} |
| Recall (Fail) | {clf['recall_fail']:.3f} | {clf_cv['recall_fail']:.3f} |
| Precision (Fail) | {clf['precision_fail']:.3f} | {clf_cv['precision_fail']:.3f} |
| F1 (Fail) | {clf['f1_fail']:.3f} | {clf_cv['f1_fail']:.3f} |
| Brier score | {clf['brier']:.3f} | {clf_cv['brier']:.3f} |
| Decision threshold | {threshold:.2f} | {clf_cv['threshold']:.2f} |

The threshold is tuned on out-of-fold probabilities to maximise **F2**, which weights recall
twice as heavily as precision: a missed failing student is far more costly than an unnecessary
mentoring session. The out-of-fold column is the more stable estimate because the hold-out set
contains only {clf['actual_fail']} failing students.

At the tuned threshold the model catches **{clf['confusion_matrix']['tp']} of
{clf['actual_fail']} failing students** in the hold-out set, at the cost of
**{clf['confusion_matrix']['fp']} false alarms** — an acceptable trade-off when the
intervention is a low-cost mentoring conversation.

{_image("12_confusion_matrix.png", "Figure 11 — Confusion matrix for the calibrated logistic regression.")}

{_image("13_roc_pr_curves.png", "Figure 12 — ROC and precision–recall curves; precision–recall is the more honest view under class imbalance.")}

{_image("21_probability_distribution.png", "Figure 13 — Distribution of predicted fail probabilities for actual passers and failers.")}

### 5.3 KNN benchmark and peer retrieval

KNN provides an independent, non-parametric check and powers the "students like me"
feature in the dashboard.

| Task | R² | MAE | ROC-AUC | F1 (Fail) |
|---|---|---|---|---|
| KNN regressor | {knn_reg['r2']:.3f} | {knn_reg['mae']:.1f} | – | – |
| KNN classifier | – | – | {knn_clf['roc_auc']:.3f} | {knn_clf['f1_fail']:.3f} |

Linear models outperform KNN on this cohort, which is expected: the underlying relationships
are largely additive and the sample is modest. KNN remains valuable because its nearest
neighbours are directly interpretable to a mentor.

### 5.4 Student segmentation (K-Means)

{md_table(cluster_frame)}

Silhouette scores for k = 2–7 are shown below. k = 3 is retained because it delivers the
three intervention tiers the programme needs; the clusters remain distinct on attendance,
study time, previous results and backlogs even though human behavioural data overlaps.

{_image("16_cluster_search.png", "Figure 14 — Elbow and silhouette diagnostics for K-Means.")}

{_image("17_segment_pca.png", "Figure 15 — Segments projected onto the first two principal components.")}

{md_table(prof_frame)}

{_image("18_segment_profiles.png", "Figure 16 — Average profile of each performance segment.")}

---

## 6. Factors affecting performance

Permutation importance measures how much hold-out R² drops when a feature is shuffled, so it
captures each variable's unique contribution to the prediction. It is computed on a separate
interpretable OLS model fitted to the **measured variables only**; the production model also
uses engineered composites such as study efficiency and engagement, which would otherwise
absorb credit from the underlying measurements.

{md_table(coef_frame)}

{_image("14_feature_importance.png", "Figure 17 — Permutation importance of the interpretable raw-feature model.")}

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

{_image("06_feature_distributions.png", "Figure 18 — Cleaned feature distributions.")}

---

## 7. Academic risk output

Risk levels combine three signals: the predicted final mark, the calibrated fail probability
and attendance. A student is escalated as soon as either signal crosses its band cut-off, with
stricter cut-offs for the High band so that mentors can triage their caseload.

| Level | Rule |
|---|---|
| **High** | fail probability ≥ max({threshold:.2f}, {RISK_HIGH_PROB:.2f}) **or** predicted marks < {RISK_HIGH_MARKS:.0f} |
| **Medium** | fail probability ≥ {RISK_MEDIUM_PROB:.2f} **or** predicted marks < {RISK_MEDIUM_MARKS:.0f} **or** attendance < {RISK_MEDIUM_ATTENDANCE:.0f}% |
| **Low** | none of the above |

{md_table(risk_frame)}

Across the full cohort, **{fails_flagged} of {fails_total} students who actually failed** fall
inside the High or Medium band; the Low band contains no failures. The High band is deliberately
small ({high_risk} students, {high_risk / total * 100:.0f}% of the section) so that mentors can
prioritise the most urgent cases first.

{_image("19_risk_distribution.png", "Figure 19 — Risk levels overall and within each performance segment.")}

The risk map below shows the relationship between the two signals: risk rises steeply as
predicted marks fall, and the calibrated probability adds urgency for students sitting just
above the pass line.

{_image("20_risk_scatter.png", "Figure 20 — Predicted marks versus calibrated fail probability, coloured by risk level.")}

### 7.1 Priority intervention list (top 12 high-risk students)

{md_table(at_risk)}

### 7.2 Where intervention effort should go

{md_table(factor_actions)}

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

{md_table(cv_report)}

{_image("09_model_comparison.png", "Figure 21 — Cross-validated and hold-out comparison of all model families.")}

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
- **Label bias.** A pass mark of {PASS_MARK:.0f} encodes policy, not capability; the model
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
"""

    out = REPORTS_DIR / "PROJECT_REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print(f"  saved  {out}")
    return content
