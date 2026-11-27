"""Model diagnostics, segmentation and risk visualisations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve

from .style import (
    PALETTE,
    RISK_COLORS,
    SEGMENT_COLORS,
    STATUS_COLORS,
    apply_style,
    save_fig,
)


def plot_model_comparison(reg_comparison: list[dict], clf_metrics: dict, knn_clf: dict) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    names = [row["model"].replace(" (tuned)", "").replace(" (deg 2)", "") for row in reg_comparison]
    cv_scores = [row["cv_r2"] for row in reg_comparison]
    test_scores = [row["test_r2"] for row in reg_comparison]
    x = np.arange(len(names))
    width = 0.36
    axes[0].bar(x - width / 2, cv_scores, width, label="5-fold CV R²", color=PALETTE["blue"])
    axes[0].bar(x + width / 2, test_scores, width, label="Hold-out R²", color=PALETTE["sky"])
    for i, (cv, test) in enumerate(zip(cv_scores, test_scores)):
        axes[0].text(i - width / 2, cv + 0.01, f"{cv:.2f}", ha="center", fontsize=8)
        axes[0].text(i + width / 2, test + 0.01, f"{test:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, names, rotation=12, fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("R² score")
    axes[0].set_title("Linear model selection: final-mark prediction")
    axes[0].legend(loc="lower right")

    clf_names = ["Logistic Regression", "KNN Classifier"]
    aucs = [clf_metrics["roc_auc"], knn_clf["roc_auc"]]
    f1s = [clf_metrics["f1_fail"], knn_clf["f1_fail"]]
    recalls = [clf_metrics["recall_fail"], knn_clf["recall_fail"]]
    x2 = np.arange(len(clf_names))
    axes[1].bar(x2 - width, aucs, width, label="ROC-AUC", color=PALETTE["teal"])
    axes[1].bar(x2, f1s, width, label="F1 (Fail)", color=PALETTE["amber"])
    axes[1].bar(x2 + width, recalls, width, label="Recall (Fail)", color=PALETTE["red"])
    for i in range(len(clf_names)):
        for j, value in enumerate([aucs[i], f1s[i], recalls[i]]):
            axes[1].text(i - width + j * width, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x2, clf_names)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Pass / fail classifiers on the hold-out set")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "09_model_comparison.png")


def plot_predicted_vs_actual(y_test, pred, metrics: dict) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(y_test, pred, s=28, alpha=0.65, color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
    limits = [0, 100]
    ax.plot(limits, limits, linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Perfect prediction")
    ax.axhline(40, color=PALETTE["red"], linewidth=0.8, linestyle=":")
    ax.axvline(40, color=PALETTE["red"], linewidth=0.8, linestyle=":")
    ax.set_xlim(25, 100)
    ax.set_ylim(25, 100)
    ax.set_xlabel("Actual final marks")
    ax.set_ylabel("Predicted final marks")
    ax.set_title(
        f"Predicted vs actual  (R² = {metrics['r2']:.2f}, MAE = {metrics['mae']:.1f})"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_fig(fig, "10_predicted_vs_actual.png")


def plot_residuals(y_test, pred) -> None:
    apply_style()
    residuals = np.asarray(y_test) - np.asarray(pred)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    axes[0].scatter(pred, residuals, s=24, alpha=0.6, color=PALETTE["purple"], edgecolor="white", linewidth=0.4)
    axes[0].axhline(0, color=PALETTE["navy"], linewidth=1.2)
    axes[0].set_xlabel("Predicted marks")
    axes[0].set_ylabel("Residual (actual - predicted)")
    axes[0].set_title("Residuals vs fitted values")

    sns.histplot(residuals, bins=20, kde=True, color=PALETTE["purple"], ax=axes[1])
    axes[1].axvline(0, color=PALETTE["navy"], linewidth=1.2)
    axes[1].set_xlabel("Residual")
    axes[1].set_title(f"Residual distribution  (mean {residuals.mean():+.2f}, sd {residuals.std():.2f})")
    fig.tight_layout()
    save_fig(fig, "11_residual_analysis.png")


def plot_confusion_matrix(metrics: dict) -> None:
    apply_style()
    cm = np.array(
        [
            [metrics["confusion_matrix"]["tn"], metrics["confusion_matrix"]["fp"]],
            [metrics["confusion_matrix"]["fn"], metrics["confusion_matrix"]["tp"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Pass", "Predicted Fail"],
        yticklabels=["Actual Pass", "Actual Fail"],
        linewidths=1,
        linecolor="white",
        annot_kws={"fontsize": 14, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Confusion matrix at threshold {metrics['threshold']:.2f}\n"
        f"Recall (Fail) = {metrics['recall_fail']:.2f}   Precision = {metrics['precision_fail']:.2f}"
    )
    fig.tight_layout()
    save_fig(fig, "12_confusion_matrix.png")


def plot_roc_pr(y_fail, prob, threshold: float, roc_auc: float) -> None:
    apply_style()
    fpr, tpr, _ = roc_curve(y_fail, prob)
    precision, recall, _ = precision_recall_curve(y_fail, prob)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    axes[0].plot(fpr, tpr, color=PALETTE["blue"], linewidth=2.2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=PALETTE["slate"], linewidth=1)
    axes[0].fill_between(fpr, tpr, alpha=0.12, color=PALETTE["blue"])
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve — detecting failing students")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color=PALETTE["teal"], linewidth=2.2)
    axes[1].fill_between(recall, precision, alpha=0.12, color=PALETTE["teal"])
    axes[1].set_xlabel("Recall (share of failing students caught)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision–recall curve (operating threshold = {threshold:.2f})")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.05)
    fig.tight_layout()
    save_fig(fig, "13_roc_pr_curves.png")


def plot_feature_importance(table: pd.DataFrame) -> None:
    apply_style()
    top = table.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    colors = [PALETTE["blue"] if v >= 0 else PALETTE["red"] for v in top["importance_mean"]]
    ax.barh(
        top["feature"].str.replace("_", " ").str.title(),
        top["importance_mean"],
        xerr=top["importance_std"],
        color=colors,
        alpha=0.85,
        error_kw={"ecolor": PALETTE["slate"], "elinewidth": 1, "capsize": 3},
    )
    ax.axvline(0, color=PALETTE["navy"], linewidth=1)
    ax.set_xlabel("Drop in R² when the feature is shuffled (permutation importance)")
    ax.set_title("What drives final marks?  (measured features only)")
    fig.tight_layout()
    save_fig(fig, "14_feature_importance.png")


def plot_learning_curve(lc: dict) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    sizes = np.array(lc["train_sizes"])
    ax.plot(sizes, lc["train_mean"], marker="o", color=PALETTE["blue"], label="Training R²")
    ax.fill_between(sizes, np.array(lc["train_mean"]) - np.array(lc["train_std"]), np.array(lc["train_mean"]) + np.array(lc["train_std"]), alpha=0.15, color=PALETTE["blue"])
    ax.plot(sizes, lc["val_mean"], marker="s", color=PALETTE["amber"], label="Cross-validation R²")
    ax.fill_between(sizes, np.array(lc["val_mean"]) - np.array(lc["val_std"]), np.array(lc["val_mean"]) + np.array(lc["val_std"]), alpha=0.15, color=PALETTE["amber"])
    ax.set_xlabel("Training examples")
    ax.set_ylabel("R²")
    ax.set_title("Learning curve — is more data likely to help?")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "15_learning_curve.png")


def plot_cluster_search(search: pd.DataFrame) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    axes[0].plot(search["k"], search["inertia"], marker="o", color=PALETTE["navy"], linewidth=2)
    axes[0].axvline(3, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="Selected k = 3")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster SSE)")
    axes[0].set_title("Elbow method")
    axes[0].legend()

    axes[1].plot(search["k"], search["silhouette"], marker="s", color=PALETTE["teal"], linewidth=2)
    axes[1].axvline(3, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="Selected k = 3")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Cluster separation by k")
    axes[1].legend()
    fig.tight_layout()
    save_fig(fig, "16_cluster_search.png")


def plot_segments_pca(scaled_features: np.ndarray, segments: np.ndarray, scored: pd.DataFrame) -> None:
    apply_style()
    coords = PCA(n_components=2, random_state=42).fit_transform(scaled_features)
    frame = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "segment": segments,
            "marks": scored["predicted_marks"].to_numpy(),
        }
    )
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    for segment in ["High Performing", "Average", "At-Risk"]:
        subset = frame[frame["segment"] == segment]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=34,
            alpha=0.75,
            color=SEGMENT_COLORS[segment],
            label=f"{segment} (n={len(subset)})",
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Student segments discovered by K-Means (PCA projection)")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, "17_segment_pca.png")


def plot_segment_profiles(profiles: pd.DataFrame) -> None:
    apply_style()
    metrics = {
        "Attendance %": "avg_attendance",
        "Study hrs/week": "avg_study_hours",
        "Previous marks": "avg_previous_marks",
        "Internal marks": "avg_internal",
        "Engagement index": "avg_engagement",
        "Final marks": "avg_actual_marks",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    order = ["High Performing", "Average", "At-Risk"]
    profile = profiles.set_index("segment").reindex(order)
    x = np.arange(len(metrics))
    width = 0.26
    for i, segment in enumerate(order):
        values = [profile.loc[segment, col] for col in metrics.values()]
        axes[0].bar(
            x + (i - 1) * width,
            values,
            width,
            label=segment,
            color=SEGMENT_COLORS[segment],
        )
    axes[0].set_xticks(x, metrics.keys(), rotation=20, fontsize=8.5)
    axes[0].set_ylabel("Average value")
    axes[0].set_title("Segment profiles across academic indicators")
    axes[0].legend(fontsize=8.5)

    heat = profile[list(metrics.values())].copy()
    heat.columns = list(metrics.keys())
    heat = heat.astype(float)
    normalized = (heat - heat.min()) / (heat.max() - heat.min()).replace(0, 1)
    normalized = normalized.astype(float)
    sns.heatmap(
        normalized.to_numpy(),
        annot=heat.round(1).to_numpy(dtype=str),
        fmt="",
        cmap="YlGnBu",
        cbar=False,
        linewidths=1,
        linecolor="white",
        xticklabels=list(heat.columns),
        yticklabels=list(heat.index),
        ax=axes[1],
    )
    axes[1].set_title("Normalised segment profile (annotated with raw averages)")
    axes[1].set_ylabel("")
    axes[1].set_xlabel("")
    fig.tight_layout()
    save_fig(fig, "18_segment_profiles.png")


def plot_risk_distribution(scored: pd.DataFrame) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    counts = scored["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    bars = axes[0].bar(
        counts.index,
        counts.values,
        color=[RISK_COLORS[k] for k in counts.index],
        width=0.55,
    )
    total = len(scored)
    for bar, value in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{int(value)}\n({value / total * 100:.0f}%)",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, counts.max() * 1.25)
    axes[0].set_title("Academic risk levels across SEC C")
    axes[0].set_ylabel("Students")

    table = (
        pd.crosstab(scored["segment"], scored["risk_level"])
        .reindex(index=["High Performing", "Average", "At-Risk"], columns=["Low", "Medium", "High"])
        .fillna(0)
        .astype(int)
    )
    table.plot(
        kind="barh",
        stacked=True,
        color=[RISK_COLORS["Low"], RISK_COLORS["Medium"], RISK_COLORS["High"]],
        ax=axes[1],
        width=0.55,
    )
    axes[1].set_title("Risk composition inside each performance segment")
    axes[1].set_xlabel("Students")
    axes[1].set_ylabel("")
    axes[1].legend(title="Risk", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "19_risk_distribution.png")


def plot_risk_scatter(scored: pd.DataFrame, threshold: float) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for level in ["Low", "Medium", "High"]:
        subset = scored[scored["risk_level"] == level]
        ax.scatter(
            subset["predicted_marks"],
            subset["fail_probability"] * 100,
            s=30,
            alpha=0.7,
            color=RISK_COLORS[level],
            label=f"{level} risk (n={len(subset)})",
            edgecolor="white",
            linewidth=0.4,
        )
    ax.axvline(40, color=PALETTE["slate"], linestyle=":", linewidth=1)
    ax.axhline(threshold * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.1, label=f"Fail threshold ({threshold:.0%})")
    ax.set_xlabel("Predicted final marks")
    ax.set_ylabel("Predicted fail probability (%)")
    ax.set_title("Risk map — predicted marks against calibrated fail probability")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "20_risk_scatter.png")


def plot_probability_distribution(y_fail, prob, threshold: float) -> None:
    apply_style()
    frame = pd.DataFrame(
        {
            "probability": prob * 100,
            "actual": np.where(np.asarray(y_fail) == 1, "Actual Fail", "Actual Pass"),
        }
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    sns.histplot(
        data=frame,
        x="probability",
        hue="actual",
        bins=22,
        palette={"Actual Pass": PALETTE["green"], "Actual Fail": PALETTE["red"]},
        alpha=0.65,
        ax=ax,
    )
    ax.axvline(threshold * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.4)
    ax.text(threshold * 100 + 1.5, ax.get_ylim()[1] * 0.9, "Decision threshold", fontsize=8.5, color=PALETTE["navy"])
    ax.set_xlabel("Predicted probability of failing (%)")
    ax.set_ylabel("Students")
    ax.set_title("Separation between passing and failing students")
    fig.tight_layout()
    save_fig(fig, "21_probability_distribution.png")
