"""Score a CSV of new students with the trained model bundle.

Example
-------
    python predict.py --input examples/new_students.csv --output reports/metrics/new_predictions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RISK_HIGH_MARKS,
    RISK_HIGH_PROB,
    RISK_MEDIUM_ATTENDANCE,
    RISK_MEDIUM_MARKS,
    RISK_MEDIUM_PROB,
)
from src.models import recommend_action  # noqa: E402
from src.preprocessing import add_engineered_features  # noqa: E402

CATEGORY_ALIASES = {
    "gender": {"m": "Male", "f": "Female", "male": "Male", "female": "Female", "o": "Other", "other": "Other"},
    "family_support": {"low": "Low", "medium": "Medium", "high": "High"},
    "internet_access": {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"},
    "part_time_job": {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"},
}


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


def prepare_input(raw: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    missing = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError("Input is missing required columns: " + ", ".join(missing))

    frame = raw.copy()
    medians = bundle.get("reference_medians", {})
    modes = bundle.get("reference_modes", {})

    for column in NUMERIC_FEATURES:
        series = (
            frame[column]
            .astype("string")
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        frame[column] = pd.to_numeric(series, errors="coerce")
        frame[column] = frame[column].fillna(medians.get(column, frame[column].median()))

    for column in CATEGORICAL_FEATURES:
        cleaned = frame[column].astype("string").str.strip().str.lower()
        mapped = cleaned.map(CATEGORY_ALIASES[column])
        frame[column] = mapped.fillna(cleaned.str.title()).fillna(modes.get(column, "Unknown"))

    frame = add_engineered_features(frame)
    if "student_id" not in frame.columns:
        frame["student_id"] = [f"NEW{i + 1:04d}" for i in range(len(frame))]
    if "name" not in frame.columns:
        frame["name"] = frame["student_id"]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Score new students with the SEC C model bundle")
    parser.add_argument("--input", required=True, help="CSV with the documented columns")
    parser.add_argument("--output", default="reports/metrics/new_predictions.csv")
    args = parser.parse_args()

    bundle_path = MODELS_DIR / "model_bundle.joblib"
    if not bundle_path.exists():
        raise SystemExit("Model bundle not found. Run: python run_pipeline.py")

    bundle = joblib.load(bundle_path)
    raw = pd.read_csv(args.input)
    frame = prepare_input(raw, bundle)
    X = frame[MODEL_FEATURES]

    result = frame[["student_id", "name"]].copy()
    result["predicted_final_marks"] = np.clip(bundle["regression"].predict(X), 0, 100).round(1)
    result["fail_probability"] = bundle["classification"].predict_proba(X)[:, 1].round(3)
    threshold = float(bundle["threshold"])
    result["predicted_status"] = np.where(result["fail_probability"] >= threshold, "Fail", "Pass")
    result["risk_level"] = [
        risk_level_for(m, p, a, threshold)
        for m, p, a in zip(
            result["predicted_final_marks"], result["fail_probability"], frame["attendance_pct"]
        )
    ]

    scaled = bundle["preprocessor"].transform(X)
    clusters = bundle["kmeans"].predict(scaled)
    mapping = {int(k): v for k, v in bundle["cluster_label_map"].items()}
    result["segment"] = [mapping[int(c)] for c in clusters]

    factors = [recommend_action(row) for _, row in frame.iterrows()]
    result["primary_risk_factor"] = [f[0] for f in factors]
    result["recommended_action"] = [f[1] for f in factors]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.sort_values("fail_probability", ascending=False).to_csv(out_path, index=False)

    print(result.to_string(index=False))
    print(f"\nSaved {len(result)} predictions to {out_path}")
    print("Risk levels:", result["risk_level"].value_counts().to_dict())


if __name__ == "__main__":
    main()
