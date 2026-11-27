"""Central configuration for the Student Performance Prediction project."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

RAW_DATA_FILE = DATA_RAW / "student_performance_raw.csv"
CLEAN_DATA_FILE = DATA_PROCESSED / "student_performance_clean.csv"
SCORED_DATA_FILE = METRICS_DIR / "student_predictions.csv"
METRICS_FILE = METRICS_DIR / "model_metrics.json"
SUMMARY_FILE = METRICS_DIR / "pipeline_summary.json"
FEATURE_IMPORTANCE_FILE = METRICS_DIR / "feature_importance.csv"
CV_RESULTS_FILE = METRICS_DIR / "cv_results.csv"
SEGMENT_PROFILE_FILE = METRICS_DIR / "segment_profiles.csv"
CLUSTER_SEARCH_FILE = METRICS_DIR / "cluster_search.csv"

# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_REGRESSION = "final_exam_marks"
TARGET_CLASSIFICATION = "pass_fail"
PASS_MARK = 40.0  # marks >= 40 => Pass

ID_COLUMNS = ["student_id", "name"]

NUMERIC_FEATURES = [
    "attendance_pct",
    "study_hours_per_week",
    "previous_marks",
    "assignment_score",
    "internal_assessment",
    "class_participation",
    "extracurricular_hours",
    "sleep_hours",
    "past_backlogs",
]

CATEGORICAL_FEATURES = [
    "gender",
    "family_support",
    "internet_access",
    "part_time_job",
]

ENGINEERED_FEATURES = [
    "avg_assessment",
    "study_efficiency",
    "engagement_score",
    "low_attendance",
    "has_backlogs",
    "assessment_gap",
]

MODEL_NUMERIC_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES
MODEL_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

# Raw (unengineered) feature set used for transparent factor attribution.
RAW_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Behavioural/academic subset used by K-Means. Excluding context variables
# such as gender and internet access keeps the segments interpretable and
# improves cluster separation.
SEGMENT_FEATURES = [
    "attendance_pct",
    "study_hours_per_week",
    "previous_marks",
    "internal_assessment",
    "past_backlogs",
    "engagement_score",
]

# Risk band thresholds (shared by the pipeline, dashboard and prediction CLI).
RISK_HIGH_PROB = 0.40
RISK_HIGH_MARKS = 44.0
RISK_MEDIUM_PROB = 0.22
RISK_MEDIUM_MARKS = 55.0
RISK_MEDIUM_ATTENDANCE = 60.0

RAW_NUMERIC_COLUMNS = NUMERIC_FEATURES + [TARGET_REGRESSION]
RAW_CATEGORICAL_COLUMNS = CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Engineering / validation ranges
# ---------------------------------------------------------------------------
VALID_RANGES = {
    "attendance_pct": (0.0, 100.0),
    "study_hours_per_week": (0.0, 60.0),
    "previous_marks": (0.0, 100.0),
    "assignment_score": (0.0, 100.0),
    "internal_assessment": (0.0, 100.0),
    "class_participation": (1.0, 10.0),
    "extracurricular_hours": (0.0, 30.0),
    "sleep_hours": (0.0, 14.0),
    "past_backlogs": (0.0, 10.0),
    "final_exam_marks": (0.0, 100.0),
}

# Columns winsorized with the IQR rule (kept gentle so genuine signal survives)
OUTLIER_COLUMNS = [
    "study_hours_per_week",
    "extracurricular_hours",
    "sleep_hours",
    "attendance_pct",
]

SECTION_NAME = "SEC C"
ACADEMIC_TERM = "Semester 5 (2025-26)"
