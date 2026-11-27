"""Data collection for the SEC C student performance study.

The project needs a realistic student-level table containing attendance,
study habits, previous results, internal assessment and final examination
marks.  ``generate_dataset`` builds such a table from a documented latent
ability model and deliberately injects the kinds of data-quality problems
found in real institutional exports (missing values, duplicates, unit-suffixed
numbers, inconsistent category spellings and impossible outliers).  A real
institutional CSV can be used instead via ``load_students_csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    PASS_MARK,
    RAW_CATEGORICAL_COLUMNS,
    RAW_DATA_FILE,
    RAW_NUMERIC_COLUMNS,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
)
from .utils import ensure_dirs

FIRST_NAMES = [
    "Aarav", "Aditi", "Akhil", "Ananya", "Aniket", "Anjali", "Arjun", "Avni",
    "Bhavya", "Chirag", "Deepak", "Dhruv", "Divya", "Farhan", "Gaurav",
    "Harini", "Harsh", "Ishaan", "Ishita", "Jaya", "Kabir", "Karan", "Kavya",
    "Krish", "Lakshmi", "Manish", "Meera", "Mihir", "Nandini", "Neha",
    "Nikhil", "Nisha", "Om", "Pallavi", "Pranav", "Priya", "Rahul", "Ravi",
    "Riya", "Rohan", "Sahil", "Sakshi", "Sanjay", "Sara", "Shreya", "Siddharth",
    "Simran", "Sneha", "Sourav", "Suhani", "Tanvi", "Tushar", "Uday", "Vaishnavi",
    "Varun", "Vedant", "Vidya", "Vikram", "Vinay", "Yash", "Zara", "Zoya",
]

LAST_NAMES = [
    "Agarwal", "Bansal", "Bhat", "Chandra", "Chatterjee", "Choudhary", "Das",
    "Desai", "Deshmukh", "Dutta", "Gandhi", "Gill", "Goel", "Gupta", "Hegde",
    "Iyer", "Jain", "Joshi", "Kamat", "Kapoor", "Khan", "Kohli", "Kulkarni",
    "Kumar", "Lal", "Madhavan", "Malhotra", "Mehta", "Menon", "Mishra",
    "Nair", "Nanda", "Nayak", "Patel", "Patil", "Pillai", "Prasad", "Rao",
    "Reddy", "Roy", "Sahu", "Saxena", "Sen", "Shah", "Sharma", "Shetty",
    "Singh", "Sinha", "Srinivasan", "Suri", "Tandon", "Thakur", "Tripathi",
    "Varma", "Verma", "Yadav",
]


def _latent_ability(rng: np.random.Generator, n: int) -> np.ndarray:
    """Mixture of a stable majority and a smaller academically vulnerable group.

    The vulnerable group (25%) produces the realistic low tail that makes
    pass/fail prediction and at-risk segmentation meaningful.
    """
    vulnerable = rng.random(n) < 0.20
    ability = np.where(
        vulnerable,
        rng.normal(46.0, 8.5, n),
        rng.normal(67.0, 9.0, n),
    )
    return np.clip(ability, 18.0, 96.0)


def _country_support(rng: np.random.Generator, ability: np.ndarray) -> np.ndarray:
    """Family support is mildly correlated with the latent ability."""
    scores = 0.55 * (ability - ability.mean()) / ability.std() + rng.normal(0, 1, len(ability))
    return np.select([scores < -0.55, scores > 0.55], ["Low", "High"], default="Medium")


def generate_dataset(n_students: int = 420, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = _latent_ability(rng, n_students)

    attendance = np.clip(68.0 + 0.62 * (ability - 60) + rng.normal(0, 9, n_students), 38, 100)
    study = np.clip(8.0 + 0.38 * (ability - 60) + rng.normal(0, 4, n_students), 0.5, 38)
    previous = np.clip(55.0 + 0.72 * (ability - 60) + rng.normal(0, 7, n_students), 18, 100)
    assignment = np.clip(60.0 + 0.78 * (ability - 60) + rng.normal(0, 9, n_students), 0, 100)
    internal = np.clip(58.0 + 0.80 * (ability - 60) + rng.normal(0, 8, n_students), 0, 100)
    participation = np.clip(np.round(5.4 + 0.11 * (ability - 60) + rng.normal(0, 1.4, n_students)), 1, 10)
    extracurricular = np.clip(rng.normal(4.5, 3.0, n_students), 0, 18)
    sleep = np.clip(rng.normal(7.0, 1.0, n_students), 4, 10)
    backlogs = np.clip(rng.poisson(np.clip(1.15 - 0.045 * (ability - 55), 0.05, 4.0)), 0, 6)
    family_support = _country_support(rng, ability)
    internet = np.where(rng.random(n_students) < 0.91, "Yes", "No")
    part_time = np.where(rng.random(n_students) < 0.16, "Yes", "No")
    gender = rng.choice(["Male", "Female", "Other"], n_students, p=[0.49, 0.47, 0.04])

    # Final examination is driven by ability with an added penalty for chronic
    # absence, backlog history and a job that competes with study time.
    penalty = np.where(attendance < 60, -3.5, 0.0)
    raw_score = (
        ability
        + 0.18 * (assignment - 60)
        + 0.15 * (internal - 58)
        + 0.08 * (previous - 55)
        - 1.3 * backlogs
        - 2.2 * (part_time == "Yes")
        + 0.8 * (sleep - 7.0)
        + penalty
        + rng.normal(0, 4.0, n_students)
    )
    # Calibrate to the section's historical distribution (mean 62, sd 13) while
    # preserving the individual-level signal and the low-ability tail.
    final_marks = np.clip(62.0 + 13.0 * (raw_score - raw_score.mean()) / raw_score.std(), 0, 100)
    final_marks = np.round(final_marks, 1)

    names = [
        f"{FIRST_NAMES[i % len(FIRST_NAMES)]} {LAST_NAMES[(i * 7 + i // len(FIRST_NAMES)) % len(LAST_NAMES)]}"
        for i in range(n_students)
    ]

    df = pd.DataFrame(
        {
            "student_id": [f"S24{1001 + i}" for i in range(n_students)],
            "name": names,
            "gender": gender,
            "attendance_pct": np.round(attendance, 1),
            "study_hours_per_week": np.round(study, 1),
            "previous_marks": np.round(previous, 1),
            "assignment_score": np.round(assignment, 1),
            "internal_assessment": np.round(internal, 1),
            "class_participation": participation.astype(int),
            "extracurricular_hours": np.round(extracurricular, 1),
            "sleep_hours": np.round(sleep, 1),
            "family_support": family_support,
            "internet_access": internet,
            "part_time_job": part_time,
            "past_backlogs": backlogs.astype(int),
            TARGET_REGRESSION: final_marks,
        }
    )

    return _make_dirty(df, rng)


def _make_dirty(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject realistic data-quality issues into a clean frame."""
    df = df.copy()

    # 1. Inconsistent categorical spellings / whitespace / casing.
    dirty_internet = {1: " yes", 2: "YES", 3: "Y", 4: "No ", 5: "no"}
    for idx, value in dirty_internet.items():
        df.loc[idx, "internet_access"] = value
    dirty_support = {6: " high", 7: "LOW", 8: "Medium ", 9: "medium"}
    for idx, value in dirty_support.items():
        df.loc[idx, "family_support"] = value
    dirty_gender = {10: "M", 11: "F", 12: "male", 13: "female "}
    for idx, value in dirty_gender.items():
        df.loc[idx, "gender"] = value

    # 2. Unit-suffixed numeric strings in an export.
    df["attendance_pct"] = df["attendance_pct"].astype(object)
    for idx in rng.choice(df.index, size=7, replace=False):
        df.loc[idx, "attendance_pct"] = f"{df.loc[idx, 'attendance_pct']}%"

    # 3. Impossible outliers / data-entry errors.
    df.loc[14, "study_hours_per_week"] = 82.0
    df.loc[15, "attendance_pct"] = 145.0
    df.loc[16, "attendance_pct"] = -8.0
    df.loc[17, "sleep_hours"] = 0.5
    df.loc[18, "assignment_score"] = 130.0
    df.loc[19, "previous_marks"] = 990.0

    # 4. Missing values scattered through the export.
    missing_plan = {
        "attendance_pct": 0.045,
        "study_hours_per_week": 0.035,
        "previous_marks": 0.030,
        "assignment_score": 0.050,
        "internal_assessment": 0.040,
        "class_participation": 0.025,
        "sleep_hours": 0.030,
        "family_support": 0.025,
        "internet_access": 0.020,
        TARGET_REGRESSION: 0.020,
    }
    for column, share in missing_plan.items():
        idx = rng.choice(df.index, size=max(1, int(len(df) * share)), replace=False)
        df.loc[idx, column] = np.nan

    # 5. Duplicate records (common when sections are merged).
    duplicates = df.sample(n=12, random_state=7)
    df = pd.concat([df, duplicates], ignore_index=True)

    # 6. Messy names.
    df.loc[20, "name"] = "  " + str(df.loc[20, "name"]).upper() + "  "
    df.loc[21, "name"] = str(df.loc[21, "name"]).lower()

    # Shuffle so duplicates are not adjacent.
    df = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    return df


def load_students_csv(path) -> pd.DataFrame:
    """Load a real institutional export.

    The schema expected is the one documented in ``README.md``.  Only the
    identifier columns are optional; everything else is validated during
    preprocessing.
    """
    df = pd.read_csv(path)
    missing = [c for c in RAW_NUMERIC_COLUMNS + RAW_CATEGORICAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Input CSV is missing required columns: " + ", ".join(missing)
        )
    return df


def save_raw(df: pd.DataFrame) -> None:
    ensure_dirs(RAW_DATA_FILE.parent)
    df.to_csv(RAW_DATA_FILE, index=False)
    print(f"  saved  {RAW_DATA_FILE}  ({len(df)} rows)")


if __name__ == "__main__":
    frame = generate_dataset()
    save_raw(frame)
    print(frame.head())
