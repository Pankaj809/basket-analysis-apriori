from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_support_confidence(rules_df: pd.DataFrame, out_path: Path, title: str) -> None:
    """Scatter plot: support vs confidence (colored by lift)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rules_df.empty:
        plt.figure(figsize=(9, 6))
        plt.title(title)
        plt.text(
            0.5,
            0.55,
            "No rules met the thresholds",
            ha="center",
            va="center",
            fontsize=12,
        )
        plt.text(
            0.5,
            0.45,
            "Tip: lower min_support/min_confidence or analyze frequent items",
            ha="center",
            va="center",
            fontsize=10,
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=160)
        plt.close()
        return
    plt.figure(figsize=(9, 6))
    ax = sns.scatterplot(
        data=rules_df,
        x="support",
        y="confidence",
        hue="lift",
        palette="viridis",
        edgecolor=None,
    )
    ax.set_title(title)
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_top_rules_by_lift(rules_df: pd.DataFrame, out_path: Path, title: str, top_n: int = 10) -> None:
    """Bar chart of top-N rules by lift."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rules_df.empty:
        plt.figure(figsize=(10, 6))
        plt.title(title)
        plt.text(
            0.5,
            0.55,
            "No rules met the thresholds",
            ha="center",
            va="center",
            fontsize=12,
        )
        plt.text(
            0.5,
            0.45,
            "This often happens in sparse datasets (few repeated pairs)",
            ha="center",
            va="center",
            fontsize=10,
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=160)
        plt.close()
        return

    df = rules_df.sort_values("lift", ascending=False).head(top_n).copy()
    df["rule"] = df["antecedents"].astype(str) + " -> " + df["consequents"].astype(str)

    plt.figure(figsize=(10, 6))
    # seaborn>=0.14 deprecates `palette` without `hue`
    ax = sns.barplot(data=df, x="lift", y="rule", hue="rule", palette="mako", legend=False)
    ax.set_title(title)
    ax.set_xlabel("Lift")
    ax.set_ylabel("Rule")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
