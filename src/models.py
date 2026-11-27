"""Model training, tuning, evaluation and student-level scoring.

Four model families are used, matching the project brief:

* Linear Regression  -> final examination marks (with Ridge / polynomial tuning)
* Logistic Regression -> probability that a student fails (positive class = Fail)
* K-Nearest Neighbours -> similar-peer retrieval + an independent benchmark
* K-Means              -> High Performing / Average / At-Risk segmentation
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    METRICS_DIR,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RISK_HIGH_MARKS,
    RISK_HIGH_PROB,
    RISK_MEDIUM_ATTENDANCE,
    RISK_MEDIUM_MARKS,
    RISK_MEDIUM_PROB,
    SEGMENT_FEATURES,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
    TEST_SIZE,
)
from .utils import ensure_dirs, save_json

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEGMENT_LABELS = ["At-Risk", "Average", "High Performing"]
RISK_ORDER = ["Low", "Medium", "High"]


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    numeric_features = numeric_features or MODEL_NUMERIC_FEATURES
    categorical_features = categorical_features or MODEL_CATEGORICAL_FEATURES
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_features),
            ("cat", categorical, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_dataset(df: pd.DataFrame) -> dict:
    X = df[MODEL_FEATURES].copy()
    y_reg = df[TARGET_REGRESSION].astype(float)
    y_fail = (df[TARGET_CLASSIFICATION] == "Fail").astype(int)

    X_train, X_test, y_train, y_test, fail_train, fail_test = train_test_split(
        X,
        y_reg,
        y_fail,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_fail,
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "fail_train": fail_train,
        "fail_test": fail_test,
        "train_index": X_train.index.to_numpy(),
        "test_index": X_test.index.to_numpy(),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred, n_features: int) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    adjusted = 1.0 - (1.0 - r2) * (n - 1) / max(n - n_features - 1, 1)
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {
        "r2": round(float(r2), 4),
        "adjusted_r2": round(float(adjusted), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "mape_pct": round(mape, 2),
        "n_test": int(n),
    }


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision_fail": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_fail": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_fail": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
        "n_test": int(len(y_true)),
        "actual_fail": int(y_true.sum()),
        "predicted_fail": int(y_pred.sum()),
    }


def _cv_summary(cv_result: dict, prefix: str, model_name: str, task: str) -> list[dict]:
    rows = []
    for key, values in cv_result.items():
        if not key.startswith("test_"):
            continue
        metric = key.replace("test_", "")
        rows.append(
            {
                "model": model_name,
                "task": task,
                "metric": metric,
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
                "folds": len(values),
                "cv_type": prefix,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Regression: final marks
# ---------------------------------------------------------------------------
def train_regression(X_train, y_train, X_test, y_test) -> dict:
    print("  training linear regression candidates ...")
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "LinearRegression": Pipeline(
            [("pre", build_preprocessor()), ("model", LinearRegression())]
        ),
        "Ridge (tuned)": Pipeline(
            [("pre", build_preprocessor()), ("model", Ridge(random_state=RANDOM_STATE))]
        ),
        "Polynomial Ridge (deg 2)": Pipeline(
            [
                ("pre", build_preprocessor()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("model", Ridge(random_state=RANDOM_STATE)),
            ]
        ),
    }
    grids = {
        "LinearRegression": {},
        "Ridge (tuned)": {"model__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0]},
        "Polynomial Ridge (deg 2)": {"model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
    }

    comparison = []
    fitted = {}
    for name, pipeline in candidates.items():
        search = GridSearchCV(
            pipeline,
            grids[name],
            cv=kfold,
            scoring="r2",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        metrics = regression_metrics(y_test, pred, X_test.shape[1])
        comparison.append(
            {
                "model": name,
                "cv_r2": round(float(search.best_score_), 4),
                "test_r2": metrics["r2"],
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "best_params": search.best_params_,
            }
        )
        fitted[name] = search
        print(
            f"    {name:<26} CV R2={search.best_score_:.3f} "
            f"test R2={metrics['r2']:.3f} MAE={metrics['mae']:.2f}"
        )

    best_name = max(comparison, key=lambda row: (row["cv_r2"], -row["test_mae"]))["model"]
    best_search = fitted[best_name]
    best_model = best_search.best_estimator_

    # 5-fold CV on the selected estimator for the report.
    cv = cross_validate(
        best_model,
        X_train,
        y_train,
        cv=kfold,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
        },
        return_train_score=True,
    )
    cv_rows = _cv_summary(cv, "KFold-5", best_name, "regression")

    pred_test = best_model.predict(X_test)
    metrics = regression_metrics(y_test, pred_test, X_test.shape[1])
    metrics["model"] = best_name
    metrics["best_params"] = best_search.best_params_
    metrics["cv_r2_mean"] = round(float(np.mean(cv["test_r2"])), 4)
    metrics["cv_r2_std"] = round(float(np.std(cv["test_r2"])), 4)
    metrics["cv_mae_mean"] = round(float(-np.mean(cv["test_mae"])), 3)
    metrics["cv_rmse_mean"] = round(float(-np.mean(cv["test_rmse"])), 3)

    # Learning curve (selected model, training-set R2 vs CV R2).
    sizes, train_scores, val_scores = learning_curve(
        best_model,
        X_train,
        y_train,
        train_sizes=np.linspace(0.2, 1.0, 6),
        cv=kfold,
        scoring="r2",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    # Interpretable coefficients from a plain OLS fit on the same features.
    ols = Pipeline([("pre", build_preprocessor()), ("model", LinearRegression())])
    ols.fit(X_train, y_train)
    names = ols.named_steps["pre"].get_feature_names_out()
    coefs = pd.DataFrame(
        {"feature": names, "coefficient": ols.named_steps["model"].coef_}
    )
    coefs["abs_coefficient"] = coefs["coefficient"].abs()
    coefs = coefs.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    return {
        "model": best_model,
        "model_name": best_name,
        "metrics": metrics,
        "comparison": comparison,
        "cv_rows": cv_rows,
        "learning_curve": {
            "train_sizes": sizes.tolist(),
            "train_mean": train_scores.mean(axis=1).tolist(),
            "train_std": train_scores.std(axis=1).tolist(),
            "val_mean": val_scores.mean(axis=1).tolist(),
            "val_std": val_scores.std(axis=1).tolist(),
        },
        "coefficients": coefs,
        "predictions_test": pred_test,
    }


# ---------------------------------------------------------------------------
# Classification: Pass / Fail
# ---------------------------------------------------------------------------
def _best_threshold(y_true, probabilities) -> tuple[float, list[dict]]:
    """Choose the operating point that maximises F2 (recall-weighted).

    Missing a student who goes on to fail is more costly than inviting a
    passing student to a mentoring session, so recall is weighted twice as
    heavily as precision (beta = 2).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    beta_sq = 4.0
    denominator = beta_sq * precision + recall
    fbeta = np.divide(
        (1 + beta_sq) * precision * recall,
        denominator,
        out=np.zeros_like(precision),
        where=denominator > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best_idx = int(np.argmax(fbeta[:-1])) if len(thresholds) else 0
    curve = [
        {
            "threshold": round(float(thresholds[i]), 3),
            "precision": round(float(precision[i]), 3),
            "recall": round(float(recall[i]), 3),
            "f1": round(float(f1[i]), 3),
            "f2": round(float(fbeta[i]), 3),
        }
        for i in range(len(thresholds))
        if i % max(1, len(thresholds) // 15) == 0
    ]
    return float(thresholds[best_idx]) if len(thresholds) else 0.5, curve


def train_classification(X_train, fail_train, X_test, fail_test) -> dict:
    print("  training logistic regression ...")
    skfold = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    base = Pipeline(
        [
            ("pre", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    grid = {
        "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "model__class_weight": [None, "balanced"],
        "model__penalty": ["l2"],
    }
    search = GridSearchCV(base, grid, cv=skfold, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, fail_train)

    # Probability calibration on top of the tuned pipeline.
    calibrated = CalibratedClassifierCV(
        estimator=search.best_estimator_, method="sigmoid", cv=5
    )
    calibrated.fit(X_train, fail_train)

    # Tune the decision threshold on out-of-fold probabilities.
    oof = cross_val_predict(
        calibrated, X_train, fail_train, cv=skfold, method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold, pr_curve = _best_threshold(fail_train, oof)
    threshold = float(np.clip(threshold, 0.10, 0.90))

    prob_test = calibrated.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(fail_test, prob_test, threshold)
    metrics["model"] = "Calibrated Logistic Regression"
    metrics["best_params"] = search.best_params_
    metrics["cv_roc_auc_mean"] = round(float(search.best_score_), 4)
    oof_metrics = classification_metrics(fail_train, oof, threshold)

    cv = cross_validate(
        calibrated,
        X_train,
        fail_train,
        cv=skfold,
        scoring={
            "roc_auc": "roc_auc",
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "balanced_accuracy": "balanced_accuracy",
        },
        n_jobs=-1,
    )
    cv_rows = _cv_summary(cv, "StratifiedKFold-5", "Logistic Regression", "classification")

    return {
        "model": calibrated,
        "model_name": "Calibrated Logistic Regression",
        "threshold": threshold,
        "metrics": metrics,
        "oof_metrics": oof_metrics,
        "pr_curve": pr_curve,
        "cv_rows": cv_rows,
        "prob_test": prob_test,
        "oof_prob": oof,
        "best_params": search.best_params_,
    }


# ---------------------------------------------------------------------------
# KNN: similar students + benchmark
# ---------------------------------------------------------------------------
def train_knn(X_train, y_train, fail_train, X_test, y_test, fail_test) -> dict:
    print("  training KNN models ...")
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    skfold = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    reg = Pipeline(
        [("pre", build_preprocessor()), ("model", KNeighborsRegressor())]
    )
    reg_grid = {
        "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 27],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }
    reg_search = GridSearchCV(
        reg, reg_grid, cv=kfold, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    reg_search.fit(X_train, y_train)
    reg_metrics = regression_metrics(
        y_test, reg_search.predict(X_test), X_test.shape[1]
    )
    reg_metrics["model"] = "KNN Regressor"
    reg_metrics["best_params"] = reg_search.best_params_

    reg_cv = cross_validate(
        reg_search.best_estimator_,
        X_train,
        y_train,
        cv=kfold,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        n_jobs=-1,
    )
    reg_rows = _cv_summary(reg_cv, "KFold-5", "KNN Regressor", "regression")

    clf = Pipeline(
        [("pre", build_preprocessor()), ("model", KNeighborsClassifier())]
    )
    clf_grid = {
        "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }
    clf_search = GridSearchCV(clf, clf_grid, cv=skfold, scoring="f1", n_jobs=-1)
    clf_search.fit(X_train, fail_train)
    prob_test = clf_search.predict_proba(X_test)[:, 1]
    clf_metrics = classification_metrics(fail_test, prob_test, 0.5)
    clf_metrics["model"] = "KNN Classifier"
    clf_metrics["best_params"] = clf_search.best_params_

    clf_cv = cross_validate(
        clf_search.best_estimator_,
        X_train,
        fail_train,
        cv=skfold,
        scoring={"roc_auc": "roc_auc", "accuracy": "accuracy", "f1": "f1", "recall": "recall"},
        n_jobs=-1,
    )
    clf_rows = _cv_summary(clf_cv, "StratifiedKFold-5", "KNN Classifier", "classification")

    peer_model = NearestNeighbors(n_neighbors=5, metric="euclidean")
    return {
        "regressor": reg_search.best_estimator_,
        "classifier": clf_search.best_estimator_,
        "reg_metrics": reg_metrics,
        "clf_metrics": clf_metrics,
        "cv_rows": reg_rows + clf_rows,
        "prob_test": prob_test,
        "peer_model": peer_model,
    }


# ---------------------------------------------------------------------------
# K-Means segmentation
# ---------------------------------------------------------------------------
def train_kmeans(X_train, X_all, y_train, n_clusters: int = 3) -> dict:
    print("  segmenting students with K-Means ...")
    segment_pre = ColumnTransformer(
        transformers=[
            (
                "seg",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                SEGMENT_FEATURES,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_train_scaled = segment_pre.fit_transform(X_train)
    X_all_scaled = segment_pre.transform(X_all)

    search = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=25)
        labels = km.fit_predict(X_train_scaled)
        search.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_train_scaled, labels)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_train_scaled, labels)), 2),
                "davies_bouldin": round(float(davies_bouldin_score(X_train_scaled, labels)), 4),
            }
        )
    search_df = pd.DataFrame(search)

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=50)
    train_labels = kmeans.fit_predict(X_train_scaled)
    all_labels = kmeans.predict(X_all_scaled)

    # Order clusters by their mean final marks on the training split.
    label_map = {}
    cluster_means = {}
    for cluster in range(n_clusters):
        values = y_train[train_labels == cluster]
        cluster_means[cluster] = float(values.mean()) if len(values) else 0.0
    ordered = sorted(cluster_means, key=cluster_means.get)
    for rank, cluster in enumerate(ordered):
        label_map[cluster] = SEGMENT_LABELS[rank]

    segments = np.array([label_map[c] for c in all_labels])

    metrics = {
        "n_clusters": n_clusters,
        "silhouette": round(float(silhouette_score(X_train_scaled, train_labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_train_scaled, train_labels)), 2),
        "davies_bouldin": round(float(davies_bouldin_score(X_train_scaled, train_labels)), 4),
        "cluster_means": {str(k): round(v, 2) for k, v in cluster_means.items()},
        "label_map": {str(k): v for k, v in label_map.items()},
        "chosen_k": n_clusters,
        "search_justification": (
            "Silhouette scores for k=2..7 are reported. k=3 is retained because the "
            "intervention programme needs three actionable tiers and the three clusters "
            "remain distinct on attendance, study time, prior results and backlogs."
        ),
        "features": SEGMENT_FEATURES,
    }

    return {
        "model": kmeans,
        "preprocessor": segment_pre,
        "search": search_df,
        "metrics": metrics,
        "labels_all": all_labels,
        "segments_all": segments,
        "X_all_scaled": X_all_scaled,
        "X_train_scaled": X_train_scaled,
    }


# ---------------------------------------------------------------------------
# Feature importance and scoring
# ---------------------------------------------------------------------------
def train_factor_model(X_train, y_train, X_test, y_test) -> dict:
    """Interpretable OLS on the measured (unengineered) variables.

    The production model also uses engineered composites.  Attributing
    importance through those composites is misleading because they bundle
    several measurements, so factor analysis is done on a separate,
    transparent model using only the original features.
    """
    print("  fitting interpretable factor model ...")
    pipeline = Pipeline(
        [
            ("pre", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("model", LinearRegression()),
        ]
    )
    kfold = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=kfold,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        n_jobs=-1,
    )
    pipeline.fit(X_train, y_train)
    metrics = regression_metrics(y_test, pipeline.predict(X_test), X_test.shape[1])
    metrics["cv_r2_mean"] = round(float(np.mean(cv["test_r2"])), 4)
    metrics["cv_r2_std"] = round(float(np.std(cv["test_r2"])), 4)
    metrics["cv_mae_mean"] = round(float(-np.mean(cv["test_mae"])), 3)
    metrics["model"] = "OLS on raw measured features"

    importance = permutation_importance_table(
        pipeline, X_test, y_test, "regression", n_repeats=20
    )
    return {
        "model": pipeline,
        "metrics": metrics,
        "importance": importance,
        "cv_r2_mean": metrics["cv_r2_mean"],
    }


def permutation_importance_table(model, X_test, y_test, task: str, n_repeats: int = 15) -> pd.DataFrame:
    scoring = "r2" if task == "regression" else "roc_auc"
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    table["abs_importance"] = table["importance_mean"].abs()
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def _recommendation(row: pd.Series) -> tuple[str, str]:
    """Return (primary_risk_factor, intervention_text)."""
    if row["past_backlogs"] >= 2:
        return (
            "Backlog history",
            "Enrol in backlog clearance tutorials and set a weekly catch-up plan with the mentor.",
        )
    if row["attendance_pct"] < 70:
        return (
            "Low attendance",
            "Attendance recovery plan: counsellor call home, daily check-in and make-up sessions.",
        )
    if row["study_hours_per_week"] < 6:
        return (
            "Low study hours",
            "Structured 90-minute daily study slots plus peer study group; track hours weekly.",
        )
    if row["internal_assessment"] < 50:
        return (
            "Weak internal assessment",
            "Remedial classes for weak units and a re-test after two weeks of focused practice.",
        )
    if row["assignment_score"] < 50:
        return (
            "Poor assignment performance",
            "Assignment support clinic and weekly submission milestones with the subject teacher.",
        )
    if row["previous_marks"] < 50:
        return (
            "Weak previous results",
            "Diagnostic test to find prerequisite gaps, followed by a personalised revision plan.",
        )
    if row["class_participation"] <= 3:
        return (
            "Low class participation",
            "Pair with a high-performing peer and assign short in-class presentation tasks.",
        )
    if row["study_efficiency"] < 4:
        return (
            "Low study efficiency",
            "Time-management coaching and distraction-free study environment support.",
        )
    return ("No major risk factor", "Maintain current routine; continue monthly progress review.")


def recommend_action(row: pd.Series) -> tuple[str, str]:
    """Public wrapper used by the dashboard and any downstream service."""
    return _recommendation(row)


def score_students(
    df: pd.DataFrame,
    regression_model,
    classification_model,
    threshold: float,
    kmeans_result: dict,
    peer_model: NearestNeighbors,
    train_index: np.ndarray,
    test_index: np.ndarray,
) -> pd.DataFrame:
    X = df[MODEL_FEATURES]
    scored = df[
        [
            "student_id",
            "name",
            "gender",
            "attendance_pct",
            "study_hours_per_week",
            "previous_marks",
            "assignment_score",
            "internal_assessment",
            "class_participation",
            "past_backlogs",
            "family_support",
            "internet_access",
            "part_time_job",
            "engagement_score",
            "study_efficiency",
            TARGET_REGRESSION,
            TARGET_CLASSIFICATION,
        ]
    ].copy()

    scored["predicted_marks"] = np.clip(regression_model.predict(X), 0, 100).round(2)
    scored["fail_probability"] = classification_model.predict_proba(X)[:, 1].round(4)
    scored["predicted_status"] = np.where(
        scored["fail_probability"] >= threshold, "Fail", "Pass"
    )

    # Risk level combines predicted marks, calibrated fail probability and
    # attendance (a leading indicator that a model can smooth over).
    scored["risk_level"] = np.select(
        [
            (scored["fail_probability"] >= max(threshold, RISK_HIGH_PROB))
            | (scored["predicted_marks"] < RISK_HIGH_MARKS),
            (scored["fail_probability"] >= RISK_MEDIUM_PROB)
            | (scored["predicted_marks"] < RISK_MEDIUM_MARKS)
            | (scored["attendance_pct"] < RISK_MEDIUM_ATTENDANCE),
        ],
        ["High", "Medium"],
        default="Low",
    )

    # Segment from K-Means.
    pre = kmeans_result["preprocessor"]
    X_scaled = pre.transform(X)
    labels = kmeans_result["model"].predict(X_scaled)
    mapping = {int(k): v for k, v in kmeans_result["metrics"]["label_map"].items()}
    scored["segment"] = [mapping[int(c)] for c in labels]

    # Nearest academic peers (excluding self).
    peer_model.fit(X_scaled)
    distances, indices = peer_model.kneighbors(X_scaled, n_neighbors=4)
    peer_ids, peer_names = [], []
    for i, row_idx in enumerate(indices):
        neighbours = [j for j in row_idx[1:] if j != i][:2]
        peer_ids.append("; ".join(df.iloc[j]["student_id"] for j in neighbours))
        peer_names.append("; ".join(df.iloc[j]["name"] for j in neighbours))
    scored["similar_peers"] = peer_ids
    scored["similar_peer_names"] = peer_names

    factors = [_recommendation(row) for _, row in scored.iterrows()]
    scored["primary_risk_factor"] = [f[0] for f in factors]
    scored["recommended_action"] = [f[1] for f in factors]

    scored["actual_marks"] = scored[TARGET_REGRESSION]
    scored["residual"] = (scored["predicted_marks"] - scored["actual_marks"]).round(2)
    scored["split"] = np.where(
        scored.index.isin(train_index), "train", np.where(scored.index.isin(test_index), "test", "unused")
    )
    scored["actual_status"] = scored[TARGET_CLASSIFICATION]
    scored["status_correct"] = np.where(
        scored["predicted_status"] == scored["actual_status"], 1, 0
    )
    scored["marks_band"] = pd.cut(
        scored["predicted_marks"],
        bins=[0, 40, 50, 60, 75, 100],
        labels=["<40 (Fail risk)", "40-50", "50-60", "60-75", "75+"],
        include_lowest=True,
    ).astype(str)

    return scored


def segment_profiles(scored: pd.DataFrame) -> pd.DataFrame:
    profile = (
        scored.groupby("segment")
        .agg(
            students=("student_id", "count"),
            avg_attendance=("attendance_pct", "mean"),
            avg_study_hours=("study_hours_per_week", "mean"),
            avg_previous_marks=("previous_marks", "mean"),
            avg_internal=("internal_assessment", "mean"),
            avg_engagement=("engagement_score", "mean"),
            avg_actual_marks=("actual_marks", "mean"),
            avg_predicted_marks=("predicted_marks", "mean"),
            fail_rate=("actual_status", lambda s: (s == "Fail").mean() * 100),
            high_risk_share=("risk_level", lambda s: (s == "High").mean() * 100),
        )
        .round(2)
        .reset_index()
    )
    profile["order"] = profile["segment"].map({"At-Risk": 0, "Average": 1, "High Performing": 2})
    return profile.sort_values("order").drop(columns="order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_models(bundle: dict) -> None:
    ensure_dirs(MODELS_DIR, METRICS_DIR)
    joblib.dump(bundle, MODELS_DIR / "model_bundle.joblib")
    joblib.dump(bundle["regression"], MODELS_DIR / "linear_regression.joblib")
    joblib.dump(bundle["classification"], MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(bundle["knn_regressor"], MODELS_DIR / "knn_regressor.joblib")
    joblib.dump(bundle["knn_classifier"], MODELS_DIR / "knn_classifier.joblib")
    joblib.dump(bundle["kmeans"], MODELS_DIR / "kmeans.joblib")
    joblib.dump(bundle["preprocessor"], MODELS_DIR / "preprocessor.joblib")
    print(f"  saved  {MODELS_DIR / 'model_bundle.joblib'}")


def save_metrics(payload: dict) -> None:
    ensure_dirs(METRICS_DIR)
    save_json(payload, METRICS_DIR / "model_metrics.json")
