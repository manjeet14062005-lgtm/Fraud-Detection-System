"""
data/eda.py
───────────
Exploratory Data Analysis for the fraud detection dataset.

Produces:
  * Statistical summaries (console + CSV)
  * Class imbalance visualization
  * Feature distribution plots (fraud vs legit)
  * Correlation heatmap
  * Amount analysis
  * Time-based patterns
  * All figures saved to outputs/eda/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR, RAW_FEATURES
from utils.logger import get_logger

log = get_logger(__name__)
EDA_DIR = OUTPUT_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {0: "#2196F3", 1: "#F44336"}
LABELS  = {0: "Legitimate", 1: "Fraud"}
plt.rcParams.update({
    "figure.facecolor": "#0F1117",
    "axes.facecolor"  : "#1A1D27",
    "axes.edgecolor"  : "#333",
    "text.color"      : "#E0E0E0",
    "axes.labelcolor" : "#E0E0E0",
    "xtick.color"     : "#AAA",
    "ytick.color"     : "#AAA",
    "grid.color"      : "#2A2D3A",
    "legend.facecolor": "#1A1D27",
    "font.family"     : "DejaVu Sans",
})


# ─────────────────────────────────────────────────────────────
# SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────

def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and print detailed summary statistics split by fraud label."""
    log.info("Computing summary statistics …")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "is_fraud"]

    stats = df.groupby("is_fraud")[numeric_cols].agg(["mean", "median", "std", "min", "max"])
    stats.to_csv(EDA_DIR / "summary_statistics.csv")
    log.info(f"  Summary stats saved → {EDA_DIR / 'summary_statistics.csv'}")

    print("\n" + "=" * 80)
    print("  SUMMARY STATISTICS (Legit vs Fraud)")
    print("=" * 80)
    print(df.groupby("is_fraud")[numeric_cols[:8]].mean().round(3).T.to_string())

    fraud_rate = df["is_fraud"].mean()
    print(f"\n  Total transactions : {len(df):>10,}")
    print(f"  Legitimate         : {(df['is_fraud']==0).sum():>10,}  ({1-fraud_rate:.2%})")
    print(f"  Fraudulent         : {(df['is_fraud']==1).sum():>10,}  ({fraud_rate:.2%})")

    return stats


# ─────────────────────────────────────────────────────────────
# CLASS IMBALANCE VISUALIZATION
# ─────────────────────────────────────────────────────────────

def plot_class_imbalance(df: pd.DataFrame) -> None:
    """Bar + pie chart of class distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution — Fraud vs Legitimate",
                 fontsize=14, fontweight="bold", color="#E0E0E0")

    counts = df["is_fraud"].value_counts()
    colors = [PALETTE[0], PALETTE[1]]

    ax = axes[0]
    bars = ax.bar(["Legitimate", "Fraud"], counts.values, color=colors, width=0.5,
                  edgecolor="#555", linewidth=1.2)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"{val:,}\n({val/len(df):.1%})", ha="center", fontsize=11, color="#E0E0E0")
    ax.set_title("Transaction Counts", fontsize=12, color="#E0E0E0")
    ax.set_ylabel("Count", color="#E0E0E0")
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[1]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=["Legitimate", "Fraud"],
        autopct="%1.1f%%", colors=colors,
        startangle=90, pctdistance=0.75,
        wedgeprops={"edgecolor": "#0F1117", "linewidth": 2},
    )
    for t in texts + autotexts:
        t.set_color("#E0E0E0")
    ax.set_title("Proportion", fontsize=12, color="#E0E0E0")

    plt.tight_layout()
    _save(fig, "class_imbalance.png")


# ─────────────────────────────────────────────────────────────
# FEATURE DISTRIBUTIONS
# ─────────────────────────────────────────────────────────────

def plot_feature_distributions(df: pd.DataFrame) -> None:
    """Grid of histograms for every raw feature, split by class."""
    numeric_feats = [c for c in RAW_FEATURES if c in df.columns and df[c].dtype != object]
    n    = len(numeric_feats)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 4))
    fig.suptitle("Feature Distributions: Legitimate vs Fraud",
                 fontsize=16, fontweight="bold", color="#E0E0E0", y=1.01)
    axes = axes.flatten()

    for idx, feat in enumerate(numeric_feats):
        ax = axes[idx]
        for cls in [0, 1]:
            data = df[df["is_fraud"] == cls][feat].dropna()
            ax.hist(data, bins=50, alpha=0.65, color=PALETTE[cls],
                    label=LABELS[cls], density=True)
        ax.set_title(feat.replace("_", " ").title(), fontsize=10, color="#E0E0E0")
        ax.legend(fontsize=8, labelcolor="#E0E0E0")
        ax.spines[["top","right"]].set_visible(False)

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    _save(fig, "feature_distributions.png")


# ─────────────────────────────────────────────────────────────
# CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Full correlation matrix heatmap."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, ax=ax,
        linewidths=0.5, linecolor="#333",
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Matrix", fontsize=15, fontweight="bold",
                 color="#E0E0E0", pad=15)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    _save(fig, "correlation_heatmap.png")


# ─────────────────────────────────────────────────────────────
# AMOUNT ANALYSIS
# ─────────────────────────────────────────────────────────────

def plot_amount_analysis(df: pd.DataFrame) -> None:
    """Transaction amount: box plots, violin, and log-scale histogram."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Transaction Amount Analysis",
                 fontsize=14, fontweight="bold", color="#E0E0E0")

    groups = [df[df["is_fraud"] == c]["transaction_amount"].values for c in [0, 1]]

    bp = axes[0].boxplot(groups, labels=["Legitimate", "Fraud"],
                         patch_artist=True, notch=True,
                         boxprops={"linewidth": 1.5},
                         medianprops={"color": "yellow", "linewidth": 2})
    for patch, col in zip(bp["boxes"], [PALETTE[0], PALETTE[1]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    axes[0].set_title("Box Plot", fontsize=11, color="#E0E0E0")
    axes[0].set_ylabel("Amount ($)", color="#E0E0E0")
    axes[0].spines[["top","right"]].set_visible(False)

    parts = axes[1].violinplot(groups, positions=[1, 2], showmedians=True, showextrema=True)
    for pc, col in zip(parts["bodies"], [PALETTE[0], PALETTE[1]]):
        pc.set_facecolor(col); pc.set_alpha(0.7)
    axes[1].set_xticks([1, 2]); axes[1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1].set_title("Violin Plot", fontsize=11, color="#E0E0E0")
    axes[1].spines[["top","right"]].set_visible(False)

    for cls in [0, 1]:
        axes[2].hist(
            np.log1p(df[df["is_fraud"] == cls]["transaction_amount"]),
            bins=60, alpha=0.65, color=PALETTE[cls], label=LABELS[cls], density=True
        )
    axes[2].set_title("Log-Amount Distribution", fontsize=11, color="#E0E0E0")
    axes[2].set_xlabel("log(1 + Amount)", color="#E0E0E0")
    axes[2].legend(labelcolor="#E0E0E0")
    axes[2].spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "amount_analysis.png")


# ─────────────────────────────────────────────────────────────
# TIME PATTERNS
# ─────────────────────────────────────────────────────────────

def plot_time_patterns(df: pd.DataFrame) -> None:
    """Fraud rate by hour of day and day of week."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Temporal Fraud Patterns",
                 fontsize=14, fontweight="bold", color="#E0E0E0")

    hourly = df.groupby("transaction_hour")["is_fraud"].mean() * 100
    axes[0].bar(hourly.index, hourly.values,
                color=[PALETTE[1] if h in range(0,5) or h in range(22,24)
                       else PALETTE[0] for h in hourly.index],
                edgecolor="#333", linewidth=0.5)
    axes[0].set_title("Fraud Rate by Hour of Day", fontsize=11, color="#E0E0E0")
    axes[0].set_xlabel("Hour (24h)", color="#E0E0E0")
    axes[0].set_ylabel("Fraud Rate (%)", color="#E0E0E0")
    axes[0].axhline(df["is_fraud"].mean()*100, color="yellow",
                    linestyle="--", lw=1.5, label="Avg fraud rate")
    axes[0].legend(labelcolor="#E0E0E0")
    axes[0].spines[["top","right"]].set_visible(False)

    day_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    daily = df.groupby("transaction_day")["is_fraud"].mean() * 100
    axes[1].bar(range(len(daily)), daily.values, color="#9C27B0",
                edgecolor="#333", linewidth=0.5)
    axes[1].set_xticks(range(7)); axes[1].set_xticklabels(day_labels)
    axes[1].set_title("Fraud Rate by Day of Week", fontsize=11, color="#E0E0E0")
    axes[1].set_xlabel("Day", color="#E0E0E0")
    axes[1].set_ylabel("Fraud Rate (%)", color="#E0E0E0")
    axes[1].spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "time_patterns.png")


# ─────────────────────────────────────────────────────────────
# FRAUD INDICATORS
# ─────────────────────────────────────────────────────────────

def plot_fraud_indicators(df: pd.DataFrame) -> None:
    """Fraud rate for binary/categorical features."""
    binary_feats = ["card_present", "foreign_transaction", "chip_used",
                    "online_order", "merchant_category"]
    binary_feats = [f for f in binary_feats if f in df.columns]

    fig, axes = plt.subplots(1, len(binary_feats), figsize=(4 * len(binary_feats), 5))
    fig.suptitle("Fraud Rate by Key Indicators",
                 fontsize=14, fontweight="bold", color="#E0E0E0")

    for ax, feat in zip(axes, binary_feats):
        rates = df.groupby(feat)["is_fraud"].mean() * 100
        colors = [PALETTE[0] if i == 0 else PALETTE[1] for i in range(len(rates))]
        ax.bar(rates.index.astype(str), rates.values, color=colors,
               edgecolor="#555", linewidth=0.8)
        ax.set_title(feat.replace("_", "\n"), fontsize=10, color="#E0E0E0")
        ax.set_ylabel("Fraud Rate (%)" if feat == binary_feats[0] else "")
        ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "fraud_indicators.png")


# ─────────────────────────────────────────────────────────────
# FULL EDA RUN
# ─────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    """Run the complete EDA suite and save all plots."""
    log.info("=" * 60)
    log.info("EDA — START")
    log.info("=" * 60)

    summary_statistics(df)
    plot_class_imbalance(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_amount_analysis(df)
    plot_time_patterns(df)
    plot_fraud_indicators(df)

    log.info(f"EDA complete — all plots saved to {EDA_DIR}")


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, name: str) -> None:
    path = EDA_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Saved → {path}")


if __name__ == "__main__":
    from data_pipeline import simulate_transactions
    df = simulate_transactions(n_legit=9700, n_fraud=300)
    run_eda(df)
