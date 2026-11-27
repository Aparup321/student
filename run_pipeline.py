"""End-to-end pipeline: collect -> clean -> analyse -> model -> score -> report.

Usage
-----
    python run_pipeline.py                 # full run
    python run_pipeline.py --regenerate    # rebuild the raw dataset first
    python run_pipeline.py --fast          # skip optional diagnostics
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import analysis, models, visualization  # noqa: E402
from src.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CLEAN_DATA_FILE,
    CLUSTER_SEARCH_FILE,
    CV_RESULTS_FILE,
    FEATURE_IMPORTANCE_FILE,
    METRICS_DIR,
    METRICS_FILE,
    MODEL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RAW_DATA_FILE,
    RAW_MODEL_FEATURES,
    REPORTS_DIR,
    SCORED_DATA_FILE,
    SEGMENT_PROFILE_FILE,
    SUMMARY_FILE,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
)  # noqa: E402
from src.data_collection import generate_dataset, load_students_csv, save_raw  # noqa: E402
from src.preprocessing import run_preprocessing, save_clean  # noqa: E402
from src.report import build_report  # noqa: E402
from src.utils import ensure_dirs, save_json, to_native  # noqa: E402


def banner(text: str) -> None:
    print(f"\n{'=' * 74}\n{text}\n{'=' * 74}")


def step_collect(regenerate: bool) -> pd.DataFrame:
    banner("STEP 1/7  COLLECT DATA")
    ensure_dirs(RAW_DATA_FILE.parent, METRICS_DIR, MODELS_DIR, REPORTS_DIR)
    if regenerate and RAW_DATA_FILE.exists():
        RAW_DATA_FILE.unlink()
        print("  removed previous raw dataset")
    if not RAW_DATA_FILE.exists():
        print("  no raw dataset found - generating a realistic SEC C cohort")
        frame = generate_dataset()
        save_raw(frame)
    else:
        frame = pd.read_csv(RAW_DATA_FILE)
        print(f"  loaded {RAW_DATA_FILE}  ({len(frame)} rows)")
    return frame


def step_preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    banner("STEP 2/7  PREPROCESS DATA")
    clean, report = run_preprocessing(raw)
    save_clean(clean)
    save_json(report, METRICS_DIR / "preprocessing_report.json")
    print(
        f"  removed {report['duplicates_removed']} duplicates, "
        f"{report.get('rows_without_target_removed', 0)} rows without target"
    )
    print(
        f"  imputed {sum(report.get('imputed', {}).values())} missing cells, "
        f"capped {sum(report.get('outliers_capped', {}).values())} outliers"
    )
    print(
        f"  clean cohort: {report['rows_clean']} students | "
        f"mean {report['target_mean']:.1f} | "
        f"fail rate {report['class_balance']['fail_pct']:.1f}%"
    )
    return clean, report


def step_analyse(clean: pd.DataFrame) -> dict:
    banner("STEP 3/7  ANALYSE DATA")
    stats = analysis.run_eda(clean)
    stats["top_factors"] = [
        {
            "feature": row["feature"],
            "pearson_r": row["pearson_r"],
            "p_value": row["pearson_p"],
        }
        for row in stats["correlations"][:5]
    ]
    save_json(stats, METRICS_DIR / "eda_stats.json")
    strongest = stats["correlations"][0]
    print(
        f"  strongest driver: {strongest['feature']} "
        f"(r = {strongest['pearson_r']:+.2f}, p = {strongest['pearson_p']:.2g})"
    )
    return stats


def step_models(clean: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    banner("STEP 4/7  BUILD & OPTIMISE MODELS")
    split = models.split_dataset(clean)
    print(
        f"  split: {len(split['X_train'])} train / {len(split['X_test'])} test "
        f"(stratified on pass/fail, random_state=42)"
    )

    reg = models.train_regression(
        split["X_train"], split["y_train"], split["X_test"], split["y_test"]
    )
    clf = models.train_classification(
        split["X_train"], split["fail_train"], split["X_test"], split["fail_test"]
    )
    knn = models.train_knn(
        split["X_train"],
        split["y_train"],
        split["fail_train"],
        split["X_test"],
        split["y_test"],
        split["fail_test"],
    )
    kmeans = models.train_kmeans(
        split["X_train"],
        clean[MODEL_FEATURES],
        split["y_train"],
        n_clusters=3,
    )

    print("  computing permutation importance ...")
    raw_train = clean.loc[split["train_index"], RAW_MODEL_FEATURES]
    raw_test = clean.loc[split["test_index"], RAW_MODEL_FEATURES]
    factor = models.train_factor_model(
        raw_train, split["y_train"], raw_test, split["y_test"]
    )
    reg_importance = factor["importance"]
    clf_importance = models.permutation_importance_table(
        clf["model"], split["X_test"], split["fail_test"], "classification", n_repeats=10
    )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "regression": reg["metrics"],
        "regression_comparison": reg["comparison"],
        "regression_learning_curve": reg["learning_curve"],
        "factor_model": factor["metrics"],
        "classification": clf["metrics"],
        "classification_cv": clf["oof_metrics"],
        "classification_pr_curve": clf["pr_curve"],
        "knn_regression": knn["reg_metrics"],
        "knn_classification": knn["clf_metrics"],
        "kmeans": kmeans["metrics"],
        "threshold": clf["threshold"],
    }
    models.save_metrics(payload)

    cv_rows = reg["cv_rows"] + clf["cv_rows"] + knn["cv_rows"]
    cv_frame = pd.DataFrame(cv_rows)
    cv_frame.to_csv(CV_RESULTS_FILE, index=False)
    print(f"  saved  {CV_RESULTS_FILE}")

    importance = reg_importance.copy()
    importance.insert(0, "task", "regression (R²)")
    clf_imp = clf_importance.copy()
    clf_imp.insert(0, "task", "classification (ROC-AUC)")
    pd.concat([importance, clf_imp], ignore_index=True).to_csv(
        FEATURE_IMPORTANCE_FILE, index=False
    )
    print(f"  saved  {FEATURE_IMPORTANCE_FILE}")

    kmeans["search"].to_csv(CLUSTER_SEARCH_FILE, index=False)
    print(f"  saved  {CLUSTER_SEARCH_FILE}")

    # Plots that need predictions.
    visualization.plot_model_comparison(
        reg["comparison"], clf["metrics"], knn["clf_metrics"]
    )
    visualization.plot_predicted_vs_actual(
        split["y_test"], reg["predictions_test"], reg["metrics"]
    )
    visualization.plot_residuals(split["y_test"], reg["predictions_test"])
    visualization.plot_confusion_matrix(clf["metrics"])
    visualization.plot_roc_pr(
        split["fail_test"], clf["prob_test"], clf["threshold"], clf["metrics"]["roc_auc"]
    )
    visualization.plot_feature_importance(reg_importance)
    visualization.plot_learning_curve(reg["learning_curve"])
    visualization.plot_cluster_search(kmeans["search"])
    visualization.plot_probability_distribution(
        split["fail_test"], clf["prob_test"], clf["threshold"]
    )

    result = {
        "regression": reg,
        "classification": clf,
        "knn": knn,
        "kmeans": kmeans,
        "split": split,
        "reg_importance": reg_importance,
        "clf_importance": clf_importance,
        "payload": payload,
    }
    return result, cv_frame


def step_score(clean: pd.DataFrame, trained: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    banner("STEP 5/7  SCORE STUDENTS & ASSESS RISK")
    scored = models.score_students(
        clean,
        trained["regression"]["model"],
        trained["classification"]["model"],
        trained["classification"]["threshold"],
        trained["kmeans"],
        trained["knn"]["peer_model"],
        trained["split"]["train_index"],
        trained["split"]["test_index"],
    )
    profiles = models.segment_profiles(scored)
    profiles.to_csv(SEGMENT_PROFILE_FILE, index=False)

    scored_sorted = scored.sort_values("fail_probability", ascending=False).reset_index(drop=True)
    scored_sorted.to_csv(SCORED_DATA_FILE, index=False)
    print(f"  saved  {SCORED_DATA_FILE}")

    risk_counts = scored["risk_level"].value_counts()
    print(
        "  risk levels: "
        + " | ".join(f"{level} {int(risk_counts.get(level, 0))}" for level in ["High", "Medium", "Low"])
    )
    print(
        "  segments:   "
        + " | ".join(
            f"{name} {int((scored['segment'] == name).sum())}"
            for name in ["High Performing", "Average", "At-Risk"]
        )
    )

    visualization.plot_segments_pca(
        trained["kmeans"]["X_all_scaled"], trained["kmeans"]["segments_all"], scored
    )
    visualization.plot_segment_profiles(profiles)
    visualization.plot_risk_distribution(scored)
    visualization.plot_risk_scatter(scored, trained["classification"]["threshold"])

    # Test-set predictions for transparency / report appendices.
    test_rows = scored[scored["split"] == "test"].copy()
    test_frame = pd.DataFrame(
        {
            "student_id": test_rows["student_id"],
            "actual_marks": test_rows[TARGET_REGRESSION],
            "predicted_marks": test_rows["predicted_marks"],
            "actual_status": test_rows[TARGET_CLASSIFICATION],
            "predicted_status": test_rows["predicted_status"],
            "fail_probability": test_rows["fail_probability"],
            "risk_level": test_rows["risk_level"],
            "segment": test_rows["segment"],
        }
    )
    test_frame.to_csv(METRICS_DIR / "test_predictions.csv", index=False)
    return scored, profiles


def step_bundle_and_report(
    clean: pd.DataFrame,
    trained: dict,
    scored: pd.DataFrame,
    profiles: pd.DataFrame,
    eda_stats: dict,
    preprocessing_report: dict,
) -> dict:
    banner("STEP 6/7  SAVE MODELS & RESULTS")
    bundle = {
        "regression": trained["regression"]["model"],
        "classification": trained["classification"]["model"],
        "knn_regressor": trained["knn"]["regressor"],
        "knn_classifier": trained["knn"]["classifier"],
        "kmeans": trained["kmeans"]["model"],
        "preprocessor": trained["kmeans"]["preprocessor"],
        "threshold": trained["classification"]["threshold"],
        "feature_names": MODEL_FEATURES,
        "cluster_label_map": {
            int(k): v for k, v in trained["kmeans"]["metrics"]["label_map"].items()
        },
        "metrics": trained["payload"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_students": int(len(clean)),
        "reference_medians": clean[NUMERIC_FEATURES].median().round(4).to_dict(),
        "reference_modes": {
            column: str(clean[column].mode().iloc[0]) for column in CATEGORICAL_FEATURES
        },
    }
    models.save_models(bundle)
    joblib.dump(bundle, MODELS_DIR / "deployment_bundle.joblib")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "students_scored": int(len(scored)),
        "risk_counts": scored["risk_level"].value_counts().to_dict(),
        "segment_counts": scored["segment"].value_counts().to_dict(),
        "regression": trained["payload"]["regression"],
        "classification": trained["payload"]["classification"],
        "top_drivers": eda_stats["top_factors"],
        "data_quality": {
            "rows_raw": preprocessing_report["rows_raw"],
            "rows_clean": preprocessing_report["rows_clean"],
            "duplicates_removed": preprocessing_report["duplicates_removed"],
            "missing_imputed": int(sum(preprocessing_report.get("imputed", {}).values())),
            "outliers_capped": int(sum(preprocessing_report.get("outliers_capped", {}).values())),
        },
    }
    save_json(summary, SUMMARY_FILE)

    banner("STEP 7/7  BUILD PROJECT REPORT")
    build_report(
        metrics=trained["payload"],
        eda_stats=eda_stats,
        preprocessing_report=preprocessing_report,
        scored=scored,
        profiles=profiles,
        cv_frame=pd.read_csv(CV_RESULTS_FILE),
        feature_importance=trained["reg_importance"],
        cluster_search=trained["kmeans"]["search"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Student performance & academic risk pipeline")
    parser.add_argument("--regenerate", action="store_true", help="rebuild the synthetic raw dataset")
    parser.add_argument("--input", type=str, default=None, help="path to a real institutional CSV")
    parser.add_argument("--fast", action="store_true", help="skip permutation repeats and extra plots")
    args = parser.parse_args()

    started = time.time()
    banner("STUDENT PERFORMANCE PREDICTION & ACADEMIC RISK ANALYSIS  -  SEC C")

    clean: pd.DataFrame
    preprocessing_report: dict
    if args.input:
        banner("STEP 1/7  COLLECT DATA (external CSV)")
        raw = load_students_csv(args.input)
        ensure_dirs(RAW_DATA_FILE.parent, METRICS_DIR, MODELS_DIR, REPORTS_DIR)
        save_raw(raw)
        clean, preprocessing_report = step_preprocess(raw)
    else:
        raw = step_collect(args.regenerate)
        clean, preprocessing_report = step_preprocess(raw)

    eda_stats = step_analyse(clean)
    trained, _ = step_models(clean)
    scored, profiles = step_score(clean, trained)
    summary = step_bundle_and_report(
        clean, trained, scored, profiles, eda_stats, preprocessing_report
    )

    banner("DONE")
    print(f"  students scored      : {summary['students_scored']}")
    print(f"  hold-out R²          : {summary['regression']['r2']:.3f}")
    print(f"  hold-out MAE         : {summary['regression']['mae']:.2f} marks")
    print(f"  fail-detection AUC   : {summary['classification']['roc_auc']:.3f}")
    print(f"  fail recall          : {summary['classification']['recall_fail']:.3f}")
    print(f"  risk levels          : {summary['risk_counts']}")
    print(f"  elapsed              : {time.time() - started:.1f}s")
    print("\n  next:  streamlit run app/streamlit_app.py")
    print("  report: reports/PROJECT_REPORT.md\n")


if __name__ == "__main__":
    main()
