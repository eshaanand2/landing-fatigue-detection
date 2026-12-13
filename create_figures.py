from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
TABLES_DIR = REPO_ROOT / "data_processed" / "paper_tables"
FIGURES_DIR = REPO_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

MODEL_COLORS = {
    "Logistic Regression": "#1f77b4",
    "SVM": "#ff7f0e",
    "Random Forest": "#2ca02c",
}

GROUP_ORDER = [
    "Knee only",
    "Hip only",
    "Knee + hip",
    "Lower body",
    "Trunk and pelvis only",
    "Whole body",
]


def make_ablation_figure(ablation_df: pd.DataFrame) -> None:
    """Plot Balanced Accuracy and ROC-AUC across feature groups for each model."""
    models = ["Logistic Regression", "SVM", "Random Forest"]
    x = np.arange(len(GROUP_ORDER))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    metrics = ["Balanced accuracy", "ROC-AUC"]

    for ax, metric in zip(axes, metrics):
        for i, model in enumerate(models):
            sub = (
                ablation_df[ablation_df["Model"] == model]
                .set_index("Feature group")
                .reindex(GROUP_ORDER)
            )
            vals = sub[metric].values
            offset = (i - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                label=model,
                color=MODEL_COLORS.get(model),
                edgecolor="black",
                linewidth=0.5,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.004,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        ax.axhline(0.50, color="gray", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(GROUP_ORDER, rotation=25, ha="right")
        ax.set_ylim(0.42, 0.60)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Participant-Grouped CV Score")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.suptitle(
        "Feature-Group Ablation Across Models (43 Participants, 509 Trials)",
        y=1.08,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_file = FIGURES_DIR / "fig1_feature_group_ablation.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def make_perm_importance_figure(comp_df: pd.DataFrame) -> None:
    """Plot top permutation importances for Random Forest and SVM side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=False)

    panels = [
        ("Random Forest", "Feature (RF)", "Importance (RF)", MODEL_COLORS["Random Forest"]),
        ("SVM", "Feature (SVM)", "Importance (SVM)", MODEL_COLORS["SVM"]),
    ]

    for ax, (title, feat_col, imp_col, color) in zip(axes, panels):
        sub = comp_df[[feat_col, imp_col]].dropna().iloc[::-1]
        ax.barh(
            sub[feat_col],
            sub[imp_col],
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_title(f"{title} — Permutation Importance")
        ax.set_xlabel("Mean Importance")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle("Top Kinematic Features by Permutation Importance", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_file = FIGURES_DIR / "fig2_top_features_importance.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def make_lr_coef_figure(comp_df: pd.DataFrame) -> None:
    """Plot Logistic Regression coefficients from the feature comparison table."""
    sub = comp_df[["Feature (LR)", "Coef (LR)"]].dropna().copy()
    sub = sub.iloc[::-1]
    colors = [
        "#2b6cb0" if c >= 0 else "#c53030"
        for c in sub["Coef (LR)"]
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(
        sub["Feature (LR)"],
        sub["Coef (LR)"],
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_title("Logistic Regression Coefficients (Top Features)")
    ax.set_xlabel("Coefficient Weight")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_file = FIGURES_DIR / "fig3_lr_coefficients.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


def main() -> None:
    ablation_path = TABLES_DIR / "table3_feature_group_ablation.csv"
    comp_path = TABLES_DIR / "table4_top_features.csv"

    ablation_df = pd.read_csv(ablation_path)
    comp_df = pd.read_csv(comp_path)

    make_ablation_figure(ablation_df)
    make_perm_importance_figure(comp_df)
    make_lr_coef_figure(comp_df)


if __name__ == "__main__":
    main()