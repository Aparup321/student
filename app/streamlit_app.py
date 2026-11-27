"""Streamlit dashboard for Student Performance Prediction & Academic Risk Analysis.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ACADEMIC_TERM,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PASS_MARK,
    RISK_HIGH_MARKS,
    RISK_HIGH_PROB,
    RISK_MEDIUM_ATTENDANCE,
    RISK_MEDIUM_MARKS,
    RISK_MEDIUM_PROB,
    SECTION_NAME,
)
from src.models import recommend_action  # noqa: E402
from src.style import RISK_COLORS, SEGMENT_COLORS  # noqa: E402

st.set_page_config(
    page_title="SEC C | Student Performance & Risk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}
    h1, h2, h3 {letter-spacing: -0.02em;}
    .hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        padding: 26px 30px; border-radius: 18px; color: white; margin-bottom: 18px;
        box-shadow: 0 12px 30px rgba(30, 58, 138, 0.25);
    }
    .hero h1 {color: white; margin: 0 0 6px 0; font-size: 30px;}
    .hero p {color: #dbeafe; margin: 0; font-size: 14.5px;}
    .kpi {
        background: white; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 15px 18px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        height: 108px;
    }
    .kpi .label {color: #64748b; font-size: 12px; text-transform: uppercase; letter-spacing: .06em;}
    .kpi .value {color: #0f172a; font-size: 28px; font-weight: 800; margin-top: 4px;}
    .kpi .sub {color: #94a3b8; font-size: 11.5px; margin-top: 2px;}
    .badge {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-size: 12px; font-weight: 700; letter-spacing: .02em;
    }
    .risk-high {background: #fee2e2; color: #991b1b;}
    .risk-medium {background: #fef3c7; color: #92400e;}
    .risk-low {background: #dcfce7; color: #166534;}
    .seg-high {background: #dcfce7; color: #166534;}
    .seg-average {background: #dbeafe; color: #1e40af;}
    .seg-risk {background: #fee2e2; color: #991b1b;}
    .panel {
        background: white; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .small-muted {color: #64748b; font-size: 12.5px;}
    div[data-testid="stMetricValue"] {font-size: 26px;}
    section[data-testid="stSidebar"] {background: #f8fafc;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_bundle():
    path = MODELS_DIR / "model_bundle.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_scored() -> pd.DataFrame:
    path = METRICS_DIR / "student_predictions.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    path = METRICS_DIR / name
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame:
    target = ROOT / path
    return pd.read_csv(target) if target.exists() else pd.DataFrame()


def artifacts_ready() -> bool:
    return (
        (MODELS_DIR / "model_bundle.joblib").exists()
        and (METRICS_DIR / "student_predictions.csv").exists()
    )


def badge(level: str, kind: str = "risk") -> str:
    if kind == "risk":
        cls = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}.get(level, "risk-low")
    else:
        cls = {
            "High Performing": "seg-high",
            "Average": "seg-average",
            "At-Risk": "seg-risk",
        }.get(level, "seg-average")
    return f'<span class="badge {cls}">{level}</span>'


def kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def risk_level_for(predicted_marks: float, fail_probability: float, attendance: float, threshold: float) -> str:
    if fail_probability >= max(threshold, RISK_HIGH_PROB) or predicted_marks < RISK_HIGH_MARKS:
        return "High"
    if (
        fail_probability >= RISK_MEDIUM_PROB
        or predicted_marks < RISK_MEDIUM_MARKS
        or attendance < RISK_MEDIUM_ATTENDANCE
    ):
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Guard: artefacts must exist
# ---------------------------------------------------------------------------
if not artifacts_ready():
    st.markdown(
        '<div class="hero"><h1>Student Performance & Academic Risk</h1>'
        "<p>Model artefacts are missing.</p></div>",
        unsafe_allow_html=True,
    )
    st.warning(
        "Run the pipeline first:\n\n```bash\npython run_pipeline.py --regenerate\n```\n\n"
        "It creates the dataset, trained models and reports that this dashboard reads."
    )
    st.stop()

bundle = load_bundle()
scored = load_scored()
metrics = bundle.get("metrics", {})
eda = load_json("eda_stats.json")
prep = load_json("preprocessing_report.json")
summary = load_json("pipeline_summary.json")
segments = load_table("reports/metrics/segment_profiles.csv")
cv_table = load_table("reports/metrics/cv_results.csv")
importance = load_table("reports/metrics/feature_importance.csv")
threshold = float(bundle.get("threshold", 0.3))

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 SEC C Analytics")
    st.caption(f"{ACADEMIC_TERM} · Section {SECTION_NAME.split()[-1]}")
    st.divider()
    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Student Explorer",
            "Predict a Student",
            "Model Performance",
            "Segments",
            "Data & Method",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Cohort**")
    st.caption(f"{len(scored)} students scored")
    st.markdown(
        f"{badge('High', 'risk')} {int((scored['risk_level'] == 'High').sum())} high risk &nbsp; "
        f"{badge('Medium', 'risk')} {int((scored['risk_level'] == 'Medium').sum())} medium",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**Model snapshot**")
    st.caption(
        f"Final marks · R² {metrics.get('regression', {}).get('r2', 0):.2f}\n\n"
        f"Fail detection · AUC {metrics.get('classification', {}).get('roc_auc', 0):.2f}"
    )
    st.divider()
    st.caption("Model outputs support decisions; they do not replace academic judgement.")


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.markdown(
        '<div class="hero"><h1>Student Performance & Academic Risk</h1>'
        "<p>Predicting final examination outcomes and identifying at-risk students across "
        f"Section {SECTION_NAME.split()[-1]} · {ACADEMIC_TERM}</p></div>",
        unsafe_allow_html=True,
    )

    pass_rate = (scored["actual_status"] == "Pass").mean() * 100
    high = int((scored["risk_level"] == "High").sum())
    medium = int((scored["risk_level"] == "Medium").sum())
    at_risk = int((scored["segment"] == "At-Risk").sum())
    mean_marks = scored["predicted_marks"].mean()

    cols = st.columns(5)
    with cols[0]:
        kpi("Students analysed", f"{len(scored)}", "after cleaning")
    with cols[1]:
        kpi("Predicted mean", f"{mean_marks:.1f}", "final examination / 100")
    with cols[2]:
        kpi("Current pass rate", f"{pass_rate:.0f}%", f"{int((scored['actual_status'] == 'Fail').sum())} students below {PASS_MARK:.0f}")
    with cols[3]:
        kpi("High risk", f"{high}", f"{high / len(scored) * 100:.0f}% need urgent support")
    with cols[4]:
        kpi("At-risk segment", f"{at_risk}", "K-Means cluster")

    st.write("")
    left, right = st.columns([1.15, 1.0])

    with left:
        st.markdown("#### Risk profile of the section")
        fig, ax = plt.subplots(figsize=(5.2, 3.5))
        counts = scored["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        wedges, _, autotexts = ax.pie(
            counts.values,
            colors=[RISK_COLORS["Low"], RISK_COLORS["Medium"], RISK_COLORS["High"]],
            autopct=lambda p: f"{p:.0f}%" if p > 0 else "",
            startangle=90,
            pctdistance=0.78,
            wedgeprops=dict(width=0.36, edgecolor="white", linewidth=2),
            textprops={"fontsize": 10, "fontweight": "bold", "color": "white"},
        )
        ax.text(0, 0.08, f"{len(scored)}", ha="center", va="center", fontsize=22, fontweight="bold", color="#0f172a")
        ax.text(0, -0.16, "students", ha="center", va="center", fontsize=10, color="#64748b")
        ax.legend(
            wedges,
            ["Low", "Medium", "High"],
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            frameon=False,
        )
        ax.set_aspect("equal")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    with right:
        st.markdown("#### Performance segments")
        seg_counts = scored["segment"].value_counts().reindex(["High Performing", "Average", "At-Risk"]).fillna(0)
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        bars = ax.barh(
            seg_counts.index[::-1],
            seg_counts.values[::-1],
            color=[SEGMENT_COLORS[s] for s in seg_counts.index[::-1]],
            height=0.55,
        )
        for bar, value in zip(bars, seg_counts.values[::-1]):
            ax.text(value + len(scored) * 0.01, bar.get_y() + bar.get_height() / 2, f"{int(value)}", va="center", fontsize=10, fontweight="bold", color="#334155")
        ax.set_xlim(0, seg_counts.max() * 1.18)
        ax.set_xlabel("Students")
        ax.set_title("K-Means segmentation", fontsize=11)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    st.markdown("#### What is driving performance?")
    drivers = pd.DataFrame(eda.get("correlations", [])[:6])
    if not drivers.empty:
        drivers["feature_label"] = (
            drivers["feature"].str.replace("_", " ").str.title()
        )
        fig, ax = plt.subplots(figsize=(11, 2.9))
        colors = ["#16a34a" if v > 0 else "#dc2626" for v in drivers["pearson_r"]]
        ax.barh(drivers["feature_label"][::-1], drivers["pearson_r"][::-1], color=colors[::-1], height=0.6)
        ax.axvline(0, color="#1e293b", linewidth=1)
        for i, (value, label) in enumerate(zip(drivers["pearson_r"][::-1], drivers["feature_label"][::-1])):
            ax.text(value + (0.012 if value >= 0 else -0.012), i, f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=8.5)
        ax.set_xlabel("Pearson correlation with final examination marks")
        ax.set_xlim(min(-0.1, drivers["pearson_r"].min() - 0.1), max(0.9, drivers["pearson_r"].max() + 0.12))
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.set_yticks([])
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    st.markdown("#### Students needing attention now")
    urgent = (
        scored[scored["risk_level"] == "High"]
        .sort_values("fail_probability", ascending=False)
        .head(8)[["student_id", "name", "attendance_pct", "predicted_marks", "fail_probability", "segment", "primary_risk_factor"]]
        .copy()
    )
    urgent["fail_probability"] = (urgent["fail_probability"] * 100).round(0).astype(int)
    urgent.columns = ["ID", "Name", "Attendance %", "Predicted", "Fail risk %", "Segment", "Main concern"]
    st.dataframe(urgent, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page: Student Explorer
# ---------------------------------------------------------------------------
def page_explorer() -> None:
    st.markdown(
        '<div class="hero"><h1>Student Explorer</h1>'
        "<p>Every student's predicted outcome, risk level, segment, similar peers and recommended action.</p></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        query = st.text_input("Search by name or student ID", placeholder="e.g. Aarav or S241007")
    with c2:
        risk_filter = st.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    with c3:
        segment_filter = st.multiselect(
            "Segment", ["High Performing", "Average", "At-Risk"], default=["High Performing", "Average", "At-Risk"]
        )
    with c4:
        sort_by = st.selectbox("Sort by", ["Fail probability", "Predicted marks", "Attendance"])

    view = scored.copy()
    if query:
        q = query.strip().lower()
        view = view[
            view["student_id"].str.lower().str.contains(q, na=False)
            | view["name"].str.lower().str.contains(q, na=False)
        ]
    view = view[view["risk_level"].isin(risk_filter) & view["segment"].isin(segment_filter)]
    sort_key = {
        "Fail probability": ("fail_probability", False),
        "Predicted marks": ("predicted_marks", True),
        "Attendance": ("attendance_pct", True),
    }[sort_by]
    view = view.sort_values(sort_key[0], ascending=sort_key[1])

    st.caption(f"{len(view)} of {len(scored)} students shown")

    table = view[
        [
            "student_id",
            "name",
            "attendance_pct",
            "study_hours_per_week",
            "internal_assessment",
            "predicted_marks",
            "fail_probability",
            "predicted_status",
            "risk_level",
            "segment",
            "primary_risk_factor",
        ]
    ].copy()
    table["fail_probability"] = (table["fail_probability"] * 100).round(1)
    table.columns = [
        "ID",
        "Name",
        "Attendance %",
        "Study hrs/wk",
        "Internal marks",
        "Predicted final",
        "Fail probability %",
        "Prediction",
        "Risk",
        "Segment",
        "Main concern",
    ]
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=430,
        column_config={
            "Fail probability %": st.column_config.ProgressColumn(
                "Fail probability %", min_value=0, max_value=100, format="%.1f"
            ),
            "Predicted final": st.column_config.NumberColumn("Predicted final", format="%.1f"),
        },
    )

    st.download_button(
        "⬇  Download this view as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="sec_c_student_predictions.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("#### Student detail")
    options = (view["student_id"] + " · " + view["name"]).tolist()
    if not options:
        st.info("No students match the current filters.")
        return
    selected = st.selectbox("Choose a student", options, label_visibility="collapsed")
    student_id = selected.split(" · ")[0]
    row = scored[scored["student_id"] == student_id].iloc[0]

    left, mid, right = st.columns([1.2, 1.0, 1.35])
    with left:
        st.markdown(
            f"### {row['name']}\n"
            f"<span class='small-muted'>{row['student_id']} · {row['gender']} · {row['family_support']} family support</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"{badge(row['risk_level'], 'risk')} &nbsp; {badge(row['segment'], 'segment')}",
            unsafe_allow_html=True,
        )
        st.write("")
        stats_table = pd.DataFrame(
            {
                "Indicator": [
                    "Attendance",
                    "Study hours / week",
                    "Previous marks",
                    "Assignment",
                    "Internal assessment",
                    "Participation",
                    "Backlogs",
                    "Engagement index",
                ],
                "Value": [
                    f"{row['attendance_pct']:.1f}%",
                    f"{row['study_hours_per_week']:.1f}",
                    f"{row['previous_marks']:.1f}",
                    f"{row['assignment_score']:.1f}",
                    f"{row['internal_assessment']:.1f}",
                    f"{int(row['class_participation'])}/10",
                    f"{int(row['past_backlogs'])}",
                    f"{row['engagement_score']:.0f}/100",
                ],
            }
        )
        st.dataframe(stats_table, hide_index=True, width="stretch", height=315)

    with mid:
        st.markdown("##### Prediction")
        fig, ax = plt.subplots(figsize=(3.4, 3.1))
        prob = float(row["fail_probability"]) * 100
        color = RISK_COLORS[row["risk_level"]]
        ax.pie(
            [prob, 100 - prob],
            colors=[color, "#e2e8f0"],
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.28, edgecolor="white"),
        )
        ax.text(0, 0.08, f"{prob:.0f}%", ha="center", va="center", fontsize=21, fontweight="bold", color=color)
        ax.text(0, -0.16, "fail risk", ha="center", va="center", fontsize=9, color="#64748b")
        ax.set_aspect("equal")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.metric("Predicted final marks", f"{row['predicted_marks']:.1f} / 100")
        st.caption(f"Actual final marks: {row['actual_marks']:.1f} · predicted status: **{row['predicted_status']}**")

    with right:
        st.markdown("##### Recommended intervention")
        st.markdown(
            f'<div class="panel"><b>Primary risk factor</b><br>{row["primary_risk_factor"]}'
            f'<br><br><b>Action</b><br>{row["recommended_action"]}</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**Similar academic profiles**")
        peers = str(row["similar_peer_names"]).split("; ")
        for peer in peers:
            if peer:
                st.markdown(f"- {peer}")
        st.caption("Nearest neighbours in the standardised feature space (KNN).")
        st.write("")
        st.markdown("**Quick context**")
        st.caption(
            f"Attendance {row['attendance_pct']:.0f}% · study {row['study_hours_per_week']:.0f} h/wk · "
            f"{int(row['past_backlogs'])} backlog(s) · engagement {row['engagement_score']:.0f}/100"
        )


# ---------------------------------------------------------------------------
# Page: Predict a Student
# ---------------------------------------------------------------------------
def page_predict() -> None:
    st.markdown(
        '<div class="hero"><h1>Predict a Student</h1>'
        "<p>Enter a profile to get predicted final marks, fail probability, risk level, segment and next steps.</p></div>",
        unsafe_allow_html=True,
    )

    with st.form("predict_form", border=True):
        st.markdown("##### Academic profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            attendance = st.slider("Attendance (%)", 30.0, 100.0, 72.0, 0.5)
            study = st.slider("Study hours per week", 0.0, 40.0, 8.0, 0.5)
            previous = st.slider("Previous semester marks", 0.0, 100.0, 58.0, 0.5)
            participation = st.slider("Class participation (1–10)", 1, 10, 5)
        with c2:
            assignment = st.slider("Assignment score", 0.0, 100.0, 62.0, 0.5)
            internal = st.slider("Internal assessment", 0.0, 100.0, 60.0, 0.5)
            backlogs = st.number_input("Past backlogs", 0, 10, 1)
            sleep = st.slider("Average sleep hours", 3.0, 10.0, 7.0, 0.5)
        with c3:
            extracurricular = st.slider("Extracurricular hours / week", 0.0, 20.0, 4.0, 0.5)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            support = st.selectbox("Family support", ["Low", "Medium", "High"], index=1)
            internet = st.selectbox("Internet access at home", ["Yes", "No"])
            part_time = st.selectbox("Part-time job", ["No", "Yes"])

        submitted = st.form_submit_button("Predict outcome", type="primary", width="stretch")

    if not submitted:
        st.info("Adjust the profile and press **Predict outcome**. The form starts from section medians.")
        return

    avg_assessment = (assignment + internal) / 2.0
    study_efficiency = study * attendance / 100.0
    engagement = (
        0.45 * attendance
        + 0.25 * (participation / 10.0 * 100.0)
        + 0.20 * np.clip(study / 20.0 * 100.0, 0, 100)
        + 0.10 * avg_assessment
    )
    record = pd.DataFrame(
        [
            {
                "attendance_pct": attendance,
                "study_hours_per_week": study,
                "previous_marks": previous,
                "assignment_score": assignment,
                "internal_assessment": internal,
                "class_participation": participation,
                "extracurricular_hours": extracurricular,
                "sleep_hours": sleep,
                "past_backlogs": backlogs,
                "gender": gender,
                "family_support": support,
                "internet_access": internet,
                "part_time_job": part_time,
                "avg_assessment": avg_assessment,
                "study_efficiency": study_efficiency,
                "engagement_score": engagement,
                "low_attendance": int(attendance < 75),
                "has_backlogs": int(backlogs > 0),
                "assessment_gap": internal - assignment,
            }
        ]
    )[bundle["feature_names"]]

    predicted = float(np.clip(bundle["regression"].predict(record)[0], 0, 100))
    prob = float(bundle["classification"].predict_proba(record)[0, 1])
    risk = risk_level_for(predicted, prob, attendance, threshold)

    pre = bundle["preprocessor"]
    cluster = int(bundle["kmeans"].predict(pre.transform(record))[0])
    segment = bundle["cluster_label_map"].get(cluster, bundle["cluster_label_map"].get(str(cluster), "Average"))
    factor, action = recommend_action(record.iloc[0])

    st.divider()
    st.markdown("### Predicted outcome")
    cols = st.columns(4)
    with cols[0]:
        kpi("Predicted final marks", f"{predicted:.1f}", "out of 100")
    with cols[1]:
        kpi("Fail probability", f"{prob * 100:.0f}%", f"decision threshold {threshold:.0%}")
    with cols[2]:
        kpi("Risk level", risk, "Low / Medium / High")
    with cols[3]:
        kpi("Performance segment", segment, "K-Means cluster")

    left, right = st.columns([1.05, 1.35])
    with left:
        fig, ax = plt.subplots(figsize=(5.4, 2.4))
        ax.barh([""], [predicted], color=RISK_COLORS[risk], height=0.5)
        ax.barh([""], [100 - predicted], left=[predicted], color="#e2e8f0", height=0.5)
        ax.axvline(PASS_MARK, color="#0f172a", linestyle="--", linewidth=1.2)
        ax.text(PASS_MARK + 1, 0.42, "Pass line", fontsize=8.5, color="#0f172a")
        ax.text(predicted / 2, 0, f"{predicted:.0f}", ha="center", va="center", color="white", fontweight="bold", fontsize=14)
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        ax.set_xlabel("Predicted final marks")
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

        st.markdown(
            f"{badge(risk, 'risk')} &nbsp; {badge(segment, 'segment')}",
            unsafe_allow_html=True,
        )
        st.caption(f"Predicted status: **{'Fail' if prob >= threshold else 'Pass'}**")

    with right:
        st.markdown(
            f'<div class="panel"><h4 style="margin-top:0">What to do next</h4>'
            f'<p><b>Primary concern:</b> {factor}</p><p>{action}</p></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**How this profile compares**")
        compare = pd.DataFrame(
            {
                "Indicator": ["Attendance", "Study hours", "Internal marks", "Engagement"],
                "This student": [attendance, study, internal, engagement],
                "Section median": [
                    scored["attendance_pct"].median(),
                    scored["study_hours_per_week"].median(),
                    scored["internal_assessment"].median(),
                    scored["engagement_score"].median(),
                ],
            }
        )
        compare["Difference"] = (compare["This student"] - compare["Section median"]).round(1)
        st.dataframe(compare, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------
def page_models() -> None:
    st.markdown(
        '<div class="hero"><h1>Model Performance</h1>'
        "<p>Cross-validated metrics, hold-out diagnostics and the factors behind the predictions.</p></div>",
        unsafe_allow_html=True,
    )
    reg = metrics.get("regression", {})
    clf = metrics.get("classification", {})
    clf_cv = metrics.get("classification_cv", {})
    knn_reg = metrics.get("knn_regression", {})
    knn_clf = metrics.get("knn_classification", {})

    cols = st.columns(5)
    with cols[0]:
        kpi("Regression R²", f"{reg.get('r2', 0):.2f}", f"MAE {reg.get('mae', 0):.1f} marks")
    with cols[1]:
        kpi("Regression RMSE", f"{reg.get('rmse', 0):.1f}", "marks")
    with cols[2]:
        kpi("Fail ROC-AUC", f"{clf.get('roc_auc', 0):.2f}", "hold-out set")
    with cols[3]:
        kpi("Fail recall", f"{clf.get('recall_fail', 0):.0%}", "students caught")
    with cols[4]:
        kpi("Fail precision", f"{clf.get('precision_fail', 0):.0%}", "flags that fail")

    st.write("")
    st.markdown("#### Regression model selection")
    comparison = pd.DataFrame(metrics.get("regression_comparison", []))
    if not comparison.empty:
        display = comparison[["model", "cv_r2", "test_r2", "test_mae", "test_rmse"]].copy()
        display.columns = ["Model", "CV R²", "Hold-out R²", "MAE", "RMSE"]
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(f"Selected: **{reg.get('model', '')}** · {reg.get('best_params', {}) or 'default settings'}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Classification — hold-out")
        class_table = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Balanced accuracy", "ROC-AUC", "Recall (Fail)", "Precision (Fail)", "F1 (Fail)", "Brier score"],
                "Hold-out": [
                    clf.get("accuracy", 0),
                    clf.get("balanced_accuracy", 0),
                    clf.get("roc_auc", 0),
                    clf.get("recall_fail", 0),
                    clf.get("precision_fail", 0),
                    clf.get("f1_fail", 0),
                    clf.get("brier", 0),
                ],
                "Out-of-fold": [
                    clf_cv.get("accuracy", 0),
                    clf_cv.get("balanced_accuracy", 0),
                    clf_cv.get("roc_auc", 0),
                    clf_cv.get("recall_fail", 0),
                    clf_cv.get("precision_fail", 0),
                    clf_cv.get("f1_fail", 0),
                    clf_cv.get("brier", 0),
                ],
            }
        )
        st.dataframe(
            class_table.style.format({"Hold-out": "{:.3f}", "Out-of-fold": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Decision threshold: **{threshold:.2f}** (F2-optimal, recall-weighted)")

    with right:
        st.markdown("#### KNN benchmark")
        knn_table = pd.DataFrame(
            {
                "Model": ["KNN regressor", "KNN classifier"],
                "R²": [f"{knn_reg.get('r2', 0):.3f}", "—"],
                "MAE": [f"{knn_reg.get('mae', 0):.2f}", "—"],
                "ROC-AUC": ["—", f"{knn_clf.get('roc_auc', 0):.3f}"],
                "F1 (Fail)": ["—", f"{knn_clf.get('f1_fail', 0):.3f}"],
            }
        )
        st.dataframe(knn_table, hide_index=True, width="stretch")
        st.caption("KNN also powers the similar-peer recommendations in the explorer.")
        if not cv_table.empty:
            show = cv_table[cv_table["metric"].isin(["r2", "roc_auc", "recall", "f1"])].copy()
            show["score"] = show["mean"].round(3).astype(str) + " ± " + show["std"].round(3).astype(str)
            pivot = show.pivot_table(index="model", columns="metric", values="score", aggfunc="first").reset_index()
            st.markdown("#### Cross-validation summary")
            st.dataframe(pivot, hide_index=True, width="stretch")

    st.markdown("#### Diagnostic figures")
    tab1, tab2, tab3, tab4 = st.tabs(["Regression", "Classification", "Importance & learning", "Comparison"])
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "10_predicted_vs_actual.png"), width="stretch")
        with c2:
            st.image(str(FIGURES_DIR / "11_residual_analysis.png"), width="stretch")
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "12_confusion_matrix.png"), width="stretch")
        with c2:
            st.image(str(FIGURES_DIR / "13_roc_pr_curves.png"), width="stretch")
    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "14_feature_importance.png"), width="stretch")
        with c2:
            st.image(str(FIGURES_DIR / "15_learning_curve.png"), width="stretch")
    with tab4:
        st.image(str(FIGURES_DIR / "09_model_comparison.png"), width="stretch")


# ---------------------------------------------------------------------------
# Page: Segments
# ---------------------------------------------------------------------------
def page_segments() -> None:
    st.markdown(
        '<div class="hero"><h1>Performance Segments</h1>'
        "<p>K-Means groups students into High Performing, Average and Academically At-Risk tiers.</p></div>",
        unsafe_allow_html=True,
    )
    km = metrics.get("kmeans", {})
    cols = st.columns(4)
    with cols[0]:
        kpi("Clusters", f"{km.get('n_clusters', 3)}", "selected k")
    with cols[1]:
        kpi("Silhouette", f"{km.get('silhouette', 0):.2f}", "separation quality")
    with cols[2]:
        kpi("Calinski–Harabasz", f"{km.get('calinski_harabasz', 0):.0f}", "higher is better")
    with cols[3]:
        kpi("Davies–Bouldin", f"{km.get('davies_bouldin', 0):.2f}", "lower is better")

    st.write("")
    if not segments.empty:
        st.markdown("#### Segment profiles")
        display = segments.copy()
        numeric = [c for c in display.columns if c != "segment"]
        st.dataframe(
            display.style.format({c: "{:.1f}" for c in numeric}),
            hide_index=True,
            width="stretch",
        )
        st.caption("Profiles are computed on the full cleaned cohort; cluster names are ordered by mean final marks.")

    c1, c2 = st.columns(2)
    with c1:
        st.image(str(FIGURES_DIR / "17_segment_pca.png"), width="stretch")
    with c2:
        st.image(str(FIGURES_DIR / "18_segment_profiles.png"), width="stretch")
    st.image(str(FIGURES_DIR / "19_risk_distribution.png"), width="stretch")

    st.markdown("#### Segment composition")
    pivot = pd.crosstab(scored["segment"], scored["risk_level"]).reindex(
        index=["High Performing", "Average", "At-Risk"], columns=["Low", "Medium", "High"]
    ).fillna(0).astype(int)
    st.dataframe(pivot, width="stretch")
    st.caption(
        "Risk and segment are related but not identical: most High Performing students are Low "
        "risk, while the At-Risk segment contains nearly all High-risk cases. A small number of "
        "At-Risk students carry Low risk because the segment reflects a broader behavioural profile."
    )


# ---------------------------------------------------------------------------
# Page: Data & Method
# ---------------------------------------------------------------------------
def page_data() -> None:
    st.markdown(
        '<div class="hero"><h1>Data & Method</h1>'
        "<p>How the cohort was collected, cleaned, modelled and validated — with full transparency.</p></div>",
        unsafe_allow_html=True,
    )
    dq = summary.get("data_quality", {})
    cols = st.columns(4)
    with cols[0]:
        kpi("Raw records", f"{dq.get('rows_raw', 0)}", "as exported")
    with cols[1]:
        kpi("Clean records", f"{dq.get('rows_clean', 0)}", "analysis-ready")
    with cols[2]:
        kpi("Duplicates removed", f"{dq.get('duplicates_removed', 0)}", "")
    with cols[3]:
        kpi("Values repaired", f"{dq.get('missing_imputed', 0) + dq.get('outliers_capped', 0)}", "missing + outliers")

    st.write("")
    tabs = st.tabs(["Dataset", "Cleaning log", "Methodology", "Download"])
    with tabs[0]:
        st.markdown("#### Cleaned cohort sample")
        st.dataframe(
            scored[
                [
                    "student_id",
                    "name",
                    "attendance_pct",
                    "study_hours_per_week",
                    "previous_marks",
                    "assignment_score",
                    "internal_assessment",
                    "past_backlogs",
                    "actual_marks",
                    "actual_status",
                ]
            ].head(40),
            hide_index=True,
            width="stretch",
        )
        st.caption("The full cleaned dataset is available at `data/processed/student_performance_clean.csv`.")

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Missing values imputed**")
            imputed = prep.get("imputed", {})
            if imputed:
                st.dataframe(
                    pd.DataFrame({"column": list(imputed.keys()), "cells": list(imputed.values())}),
                    hide_index=True,
                    width="stretch",
                )
            st.markdown("**Outliers capped (IQR rule)**")
            capped = prep.get("outliers_capped", {})
            if capped:
                st.dataframe(
                    pd.DataFrame({"column": list(capped.keys()), "values": list(capped.values())}),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("No residual outliers beyond the IQR fence.")
        with c2:
            st.markdown("**Invalid / impossible values rejected**")
            invalid = prep.get("invalid_values", {})
            if invalid:
                st.dataframe(
                    pd.DataFrame({"check": list(invalid.keys()), "count": list(invalid.values())}),
                    hide_index=True,
                    width="stretch",
                )
            st.markdown("**Class balance**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "class": ["Pass", "Fail"],
                        "students": [prep.get("pass_count", 0), prep.get("fail_count", 0)],
                    }
                ),
                hide_index=True,
                width="stretch",
            )

    with tabs[2]:
        st.markdown(
            f"""
**Pipeline.** Raw export → duplicate removal → category normalisation → numeric parsing and
range validation → IQR winsorising → median/mode imputation → feature engineering → stratified
80/20 split → model tuning → 5-fold cross-validation → calibrated scoring → risk rules → dashboard.

**Models.**
- *Linear Regression / Ridge* predicts final marks; OLS, Ridge (α grid) and degree-2 polynomial
  Ridge are compared by cross-validated R².
- *Logistic Regression* predicts failure probability; L2 regularisation and class weights are
  tuned by stratified CV, probabilities are Platt-calibrated, and the threshold is chosen to
  maximise F2 (recall-weighted).
- *KNN* benchmarks both tasks and retrieves each student's nearest academic peers.
- *K-Means* (k = 2–7 evaluated) segments students; k = 3 is retained for three intervention tiers.

**Risk levels.** High: fail probability ≥ max(threshold, {RISK_HIGH_PROB:.2f}) or predicted
marks < {RISK_HIGH_MARKS:.0f}. Medium: fail probability ≥ {RISK_MEDIUM_PROB:.2f}, predicted marks
< {RISK_MEDIUM_MARKS:.0f}, or attendance < {RISK_MEDIUM_ATTENDANCE:.0f}%. Otherwise Low.

**Ethics.** Predictions are decision support, never automatic punishment. The data is synthetic
and calibrated to a realistic section distribution; re-validate on real institutional data before
deployment, and give students access to their records.
            """
        )

    with tabs[3]:
        st.download_button(
            "⬇  Download all student predictions (CSV)",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="sec_c_all_predictions.csv",
            mime="text/csv",
            width="stretch",
        )
        report_path = ROOT / "reports" / "PROJECT_REPORT.md"
        if report_path.exists():
            st.download_button(
                "⬇  Download full project report (Markdown)",
                data=report_path.read_text(encoding="utf-8").encode("utf-8"),
                file_name="PROJECT_REPORT.md",
                mime="text/markdown",
                width="stretch",
            )


PAGES = {
    "Overview": page_overview,
    "Student Explorer": page_explorer,
    "Predict a Student": page_predict,
    "Model Performance": page_models,
    "Segments": page_segments,
    "Data & Method": page_data,
}

PAGES[page]()
