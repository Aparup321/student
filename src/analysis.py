"""Exploratory statistics and visualisation for the student dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from matplotlib import pyplot as plt

from .config import PASS_MARK, TARGET_REGRESSION
from .style import PALETTE, STATUS_COLORS, apply_style, save_fig

KEY_NUMERIC = [
    "attendance_pct",
    "study_hours_per_week",
    "previous_marks",
    "assignment_score",
    "internal_assessment",
    "class_participation",
    "past_backlogs",
]


def _correlation_stats(df: pd.DataFrame) -> list[dict]:
    rows = []
    for column in KEY_NUMERIC:
        if column not in df.columns:
            continue
        clean = df[[column, TARGET_REGRESSION]].dropna()
        pearson_r, pearson_p = stats.pearsonr(clean[column], clean[TARGET_REGRESSION])
        spearman_r, spearman_p = stats.spearmanr(clean[column], clean[TARGET_REGRESSION])
        rows.append(
            {
                "feature": column,
                "pearson_r": round(float(pearson_r), 3),
                "pearson_p": float(f"{pearson_p:.3g}"),
                "spearman_r": round(float(spearman_r), 3),
                "spearman_p": float(f"{spearman_p:.3g}"),
                "significant_5pct": bool(pearson_p < 0.05),
            }
        )
    return sorted(rows, key=lambda r: abs(r["pearson_r"]), reverse=True)


def _group_tests(df: pd.DataFrame) -> list[dict]:
    """Welch t-tests comparing Pass and Fail groups on key indicators."""
    rows = []
    fail = df[df["pass_fail"] == "Fail"]
    passed = df[df["pass_fail"] == "Pass"]
    for column in KEY_NUMERIC:
        a = passed[column].dropna()
        b = fail[column].dropna()
        if len(b) < 2:
            continue
        t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
        rows.append(
            {
                "feature": column,
                "pass_mean": round(float(a.mean()), 2),
                "fail_mean": round(float(b.mean()), 2),
                "difference": round(float(a.mean() - b.mean()), 2),
                "t_statistic": round(float(t_stat), 3),
                "p_value": float(f"{p_value:.3g}"),
                "significant_5pct": bool(p_value < 0.05),
            }
        )
    return rows


def _category_tests(df: pd.DataFrame) -> list[dict]:
    rows = []
    for column in ["family_support", "internet_access", "part_time_job", "gender"]:
        groups = [g[TARGET_REGRESSION].dropna() for _, g in df.groupby(column)]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            continue
        f_stat, p_value = stats.f_oneway(*groups)
        rows.append(
            {
                "variable": column,
                "test": "one-way ANOVA",
                "f_statistic": round(float(f_stat), 3),
                "p_value": float(f"{p_value:.3g}"),
                "significant_5pct": bool(p_value < 0.05),
                "group_means": {
                    str(k): round(float(v), 2)
                    for k, v in df.groupby(column)[TARGET_REGRESSION].mean().items()
                },
            }
        )
    return rows


def run_eda(df: pd.DataFrame) -> dict:
    apply_style()
    print("  generating exploratory figures ...")
    y = df[TARGET_REGRESSION]

    # 1. Target distribution -------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.histplot(y, bins=26, kde=True, color=PALETTE["blue"], edgecolor="white", ax=ax)
    ax.axvline(PASS_MARK, color=PALETTE["red"], linestyle="--", linewidth=1.6)
    ax.axvline(y.mean(), color=PALETTE["navy"], linestyle=":", linewidth=1.6)
    ax.text(PASS_MARK + 1.2, ax.get_ylim()[1] * 0.9, "Pass mark = 40", color=PALETTE["red"], fontsize=9)
    ax.text(y.mean() + 1.2, ax.get_ylim()[1] * 0.78, f"Mean = {y.mean():.1f}", color=PALETTE["navy"], fontsize=9)
    fail_share = (y < PASS_MARK).mean() * 100
    ax.set_title(f"Distribution of final examination marks  (fail rate {fail_share:.1f}%)")
    ax.set_xlabel("Final examination marks (/100)")
    ax.set_ylabel("Number of students")
    save_fig(fig, "01_target_distribution.png")

    # 2. Pass / fail balance -----------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    counts = df["pass_fail"].value_counts().reindex(["Pass", "Fail"]).fillna(0)
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[STATUS_COLORS["Pass"], STATUS_COLORS["Fail"]],
        width=0.55,
    )
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{int(value)}  ({value / total * 100:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title("Pass / Fail split")
    ax.set_ylabel("Students")
    ax.set_xlabel("")
    save_fig(fig, "02_pass_fail_balance.png")

    # 3. Correlation heatmap ------------------------------------------------
    corr_cols = KEY_NUMERIC + ["engagement_score", TARGET_REGRESSION]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.4, 7.6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.75, "label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Correlation between academic indicators and final marks")
    ax.tick_params(axis="x", rotation=35)
    save_fig(fig, "03_correlation_heatmap.png")

    # 4. Key relationships --------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))
    pairs = [
        ("attendance_pct", "Attendance (%)", PALETTE["blue"]),
        ("study_hours_per_week", "Study hours per week", PALETTE["teal"]),
        ("previous_marks", "Previous semester marks", PALETTE["purple"]),
        ("internal_assessment", "Internal assessment marks", PALETTE["amber"]),
    ]
    for ax, (column, label, color) in zip(axes.ravel(), pairs):
        sns.regplot(
            data=df,
            x=column,
            y=TARGET_REGRESSION,
            ax=ax,
            scatter_kws={"s": 16, "alpha": 0.45, "color": color, "edgecolor": "none"},
            line_kws={"color": PALETTE["navy"], "linewidth": 2},
        )
        r = df[column].corr(df[TARGET_REGRESSION])
        ax.set_title(f"{label}  (r = {r:.2f})")
        ax.set_xlabel(label)
        ax.set_ylabel("Final marks")
    fig.suptitle("How attendance, study time and prior performance relate to final marks", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "04_key_relationships.png")

    # 5. Categorical effects -----------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
    for ax, column, title in zip(
        axes,
        ["family_support", "internet_access", "part_time_job"],
        ["Family support", "Internet access", "Part-time job"],
    ):
        order = [v for v in ["Low", "Medium", "High"] if v in df[column].unique()]
        if column != "family_support":
            order = ["No", "Yes"]
        sns.boxplot(
            data=df,
            x=column,
            y=TARGET_REGRESSION,
            order=order,
            palette="Blues",
            width=0.55,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x=column,
            y=TARGET_REGRESSION,
            order=order,
            color=PALETTE["slate"],
            size=2.2,
            alpha=0.35,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Final marks" if column == "family_support" else "")
    fig.suptitle("Final marks by socio-academic context", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "05_category_effects.png")

    # 6. Feature distribution grid -----------------------------------------
    grid_cols = [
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
    fig, axes = plt.subplots(3, 3, figsize=(12.4, 9.0))
    for ax, column in zip(axes.ravel(), grid_cols):
        sns.histplot(df[column], bins=18, color=PALETTE["sky"], edgecolor="white", ax=ax)
        ax.set_title(column.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Distribution of each input feature after cleaning", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_feature_distributions.png")

    # 7. Pair plot ----------------------------------------------------------
    pair_cols = [
        "attendance_pct",
        "study_hours_per_week",
        "internal_assessment",
        TARGET_REGRESSION,
    ]
    pair_df = df[pair_cols + ["pass_fail"]].copy()
    g = sns.pairplot(
        pair_df,
        hue="pass_fail",
        palette=STATUS_COLORS,
        corner=True,
        diag_kind="kde",
        plot_kws={"s": 14, "alpha": 0.5, "edgecolor": "none"},
        height=2.35,
    )
    g.figure.suptitle("Pass and fail students separate on internal assessment and attendance", y=1.02, fontsize=12, fontweight="bold")
    save_fig(g.figure, "07_pairplot.png")

    # 8. Backlogs effect ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    sns.boxplot(
        data=df,
        x="past_backlogs",
        y=TARGET_REGRESSION,
        palette="Reds_r",
        width=0.55,
        ax=ax,
    )
    means = df.groupby("past_backlogs")[TARGET_REGRESSION].mean()
    ax.plot(means.index, means.values, color=PALETTE["navy"], marker="o", linewidth=1.8, label="Mean")
    ax.set_title("Final marks fall steadily with each backlog")
    ax.set_xlabel("Number of past backlogs")
    ax.set_ylabel("Final marks")
    ax.legend()
    save_fig(fig, "08_backlogs_effect.png")

    stats_payload = {
        "correlations": _correlation_stats(df),
        "pass_vs_fail_tests": _group_tests(df),
        "category_tests": _category_tests(df),
        "descriptive": {
            column: {
                "mean": round(float(df[column].mean()), 2),
                "std": round(float(df[column].std()), 2),
                "min": round(float(df[column].min()), 2),
                "median": round(float(df[column].median()), 2),
                "max": round(float(df[column].max()), 2),
            }
            for column in KEY_NUMERIC + [TARGET_REGRESSION]
        },
        "top_factors": [row["feature"] for row in _correlation_stats(df)[:5]],
    }
    return stats_payload
