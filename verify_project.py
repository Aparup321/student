"""Final smoke test for the delivered project (not part of the app)."""

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
required = [
    "README.md",
    "requirements.txt",
    "run_pipeline.py",
    "predict.py",
    "app/streamlit_app.py",
    "data/raw/student_performance_raw.csv",
    "data/processed/student_performance_clean.csv",
    "models/model_bundle.joblib",
    "reports/PROJECT_REPORT.md",
    "reports/metrics/student_predictions.csv",
    "reports/metrics/model_metrics.json",
    "reports/metrics/segment_profiles.csv",
    "notebooks/01_project_walkthrough.ipynb",
]
missing = [path for path in required if not (ROOT / path).exists()]
assert not missing, f"missing: {missing}"

figures = list((ROOT / "reports/figures").glob("*.png"))
assert len(figures) == 21, f"expected 21 figures, found {len(figures)}"

students = pd.read_csv(ROOT / "reports/metrics/student_predictions.csv")
assert len(students) == 412
for column in ["predicted_marks", "fail_probability", "risk_level", "segment"]:
    assert students[column].notna().all(), f"nulls in {column}"
assert set(students["risk_level"]) <= {"Low", "Medium", "High"}
assert set(students["segment"]) <= {"High Performing", "Average", "At-Risk"}

opaque = students["fail_probability"].between(0, 1).all()
assert opaque

metrics = json.loads((ROOT / "reports/metrics/model_metrics.json").read_text(encoding="utf-8"))
assert metrics["regression"]["r2"] > 0.7
assert metrics["classification"]["roc_auc"] > 0.8
assert metrics["kmeans"]["n_clusters"] == 3

report = (ROOT / "reports/PROJECT_REPORT.md").read_text(encoding="utf-8")
for section in [
    "Final-mark prediction",
    "Pass / fail prediction",
    "Academic risk output",
    "Student segmentation",
    "Factors affecting performance",
]:
    assert section.lower() in report.lower(), f"report missing section: {section}"

bundle = joblib.load(ROOT / "models/model_bundle.joblib")
assert bundle["feature_names"]
assert 0 < bundle["threshold"] < 1

notebook = json.loads((ROOT / "notebooks/01_project_walkthrough.ipynb").read_text(encoding="utf-8"))
assert notebook["nbformat"] == 4

print("FINAL CHECK PASSED")
print(f"  students scored : {len(students)}")
print(f"  figures         : {len(figures)}")
print(f"  regression R2   : {metrics['regression']['r2']}")
print(f"  fail ROC-AUC    : {metrics['classification']['roc_auc']}")
print(f"  risk bands      : {students['risk_level'].value_counts().to_dict()}")
print(f"  segments        : {students['segment'].value_counts().to_dict()}")
print(f"  report size     : {len(report):,} characters")
