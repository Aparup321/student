"""Data cleaning, validation, imputation and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    CLEAN_DATA_FILE,
    ID_COLUMNS,
    NUMERIC_FEATURES,
    OUTLIER_COLUMNS,
    PASS_MARK,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    VALID_RANGES,
)
from .utils import ensure_dirs

CATEGORY_SYNONYMS = {
    "gender": {
        "m": "Male", "male": "Male", "boy": "Male",
        "f": "Female", "female": "Female", "girl": "Female",
        "o": "Other", "other": "Other", "non-binary": "Other", "nonbinary": "Other",
    },
    "family_support": {
        "low": "Low", "l": "Low", "1": "Low",
        "medium": "Medium", "med": "Medium", "m": "Medium", "2": "Medium",
        "high": "High", "h": "High", "3": "High",
    },
    "internet_access": {
        "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes", "available": "Yes",
        "no": "No", "n": "No", "false": "No", "0": "No", "not available": "No",
    },
    "part_time_job": {
        "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
        "no": "No", "n": "No", "false": "No", "0": "No",
    },
}


def _standardise_categories(df: pd.DataFrame) -> pd.DataFrame:
    for column, mapping in CATEGORY_SYNONYMS.items():
        if column not in df.columns:
            continue
        cleaned = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        df[column] = cleaned.map(mapping).fillna(
            cleaned.str.title().where(cleaned.notna())
        )
    return df


def _coerce_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Convert numeric-looking strings (including '88.5%') and flag garbage."""
    report: dict[str, int] = {}
    for column in NUMERIC_FEATURES + [TARGET_REGRESSION]:
        if column not in df.columns:
            continue
        raw = df[column]
        cleaned = (
            raw.astype("string")
            .str.strip()
            .str.replace("%", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        numeric = pd.to_numeric(cleaned, errors="coerce")
        newly_missing = int(numeric.isna().sum() - raw.isna().sum())
        report[column] = max(0, newly_missing)

        lo, hi = VALID_RANGES[column]
        out_of_range = (numeric < lo) | (numeric > hi)
        report[f"{column}__out_of_range"] = int(out_of_range.sum())
        numeric = numeric.mask(out_of_range)
        df[column] = numeric
    return df, report


def _winsorize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clip extreme values using the IQR rule (after invalid values removed)."""
    capped: dict[str, int] = {}
    for column in OUTLIER_COLUMNS:
        series = df[column].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        before = df[column].copy()
        df[column] = df[column].clip(lower, upper)
        capped[column] = int(((before < lower) | (before > upper)).sum())
    return df, capped


def _impute(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    for column in NUMERIC_FEATURES:
        if column in df.columns and df[column].isna().any():
            median = df[column].median()
            n = int(df[column].isna().sum())
            df[column] = df[column].fillna(median)
            report.setdefault("imputed", {})[column] = n

    for column in CATEGORICAL_FEATURES:
        if column in df.columns and df[column].isna().any():
            mode = df[column].mode(dropna=True)
            fill = mode.iloc[0] if not mode.empty else "Unknown"
            n = int(df[column].isna().sum())
            df[column] = df[column].fillna(fill)
            report.setdefault("imputed", {})[column] = n
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["avg_assessment"] = df[["assignment_score", "internal_assessment"]].mean(axis=1)
    df["study_efficiency"] = df["study_hours_per_week"] * (df["attendance_pct"] / 100.0)
    df["engagement_score"] = (
        0.45 * df["attendance_pct"]
        + 0.25 * (df["class_participation"] / 10.0 * 100.0)
        + 0.20 * np.clip(df["study_hours_per_week"] / 20.0 * 100.0, 0, 100)
        + 0.10 * df["avg_assessment"]
    ).round(2)
    df["low_attendance"] = (df["attendance_pct"] < 75).astype(int)
    df["has_backlogs"] = (df["past_backlogs"] > 0).astype(int)
    df["assessment_gap"] = (df["internal_assessment"] - df["assignment_score"]).round(2)

    return df


def run_preprocessing(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    report: dict = {
        "rows_raw": int(len(df)),
        "columns_raw": int(df.shape[1]),
        "duplicates_removed": 0,
        "invalid_values": {},
        "outliers_capped": {},
        "imputed": {},
    }

    # 1. Normalise column names and text identifiers.
    df.columns = [str(c).strip().lower() for c in df.columns]
    for column in ID_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    # 2. Remove exact duplicate records.
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # 3. Standardise categorical spellings.
    df = _standardise_categories(df)

    # 4. Parse numbers, reject impossible values.
    df, coercion_report = _coerce_numeric(df)
    report["invalid_values"] = {
        key: value for key, value in coercion_report.items() if value > 0
    }

    # 5. Drop records without the target (cannot be used for supervised learning).
    before = len(df)
    df = df[df[TARGET_REGRESSION].notna()].copy()
    report["rows_without_target_removed"] = before - len(df)

    # 6. Winsorize residual extremes.
    df, capped = _winsorize(df)
    report["outliers_capped"] = {k: v for k, v in capped.items() if v > 0}

    # 7. Impute remaining missing values.
    df = _impute(df, report)

    # 8. Recompute target-derived label + engineered signals.
    df[TARGET_CLASSIFICATION] = np.where(
        df[TARGET_REGRESSION] >= PASS_MARK, "Pass", "Fail"
    )
    df = add_engineered_features(df)

    # 9. Tidy dtypes and order.
    for column in NUMERIC_FEATURES + [TARGET_REGRESSION]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)

    report.update(
        {
            "rows_clean": int(len(df)),
            "columns_clean": int(df.shape[1]),
            "missing_remaining": int(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].isna().sum().sum()),
            "fail_count": int((df[TARGET_CLASSIFICATION] == "Fail").sum()),
            "pass_count": int((df[TARGET_CLASSIFICATION] == "Pass").sum()),
            "target_mean": round(float(df[TARGET_REGRESSION].mean()), 2),
            "target_std": round(float(df[TARGET_REGRESSION].std()), 2),
        }
    )
    report["class_balance"] = {
        "pass_pct": round(report["pass_count"] / len(df) * 100, 2),
        "fail_pct": round(report["fail_count"] / len(df) * 100, 2),
    }

    return df.reset_index(drop=True), report


def save_clean(df: pd.DataFrame) -> None:
    ensure_dirs(CLEAN_DATA_FILE.parent)
    df.to_csv(CLEAN_DATA_FILE, index=False)
    print(f"  saved  {CLEAN_DATA_FILE}  ({len(df)} rows x {df.shape[1]} cols)")
