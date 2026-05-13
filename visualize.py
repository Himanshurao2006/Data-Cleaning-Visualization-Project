"""
Visualization Module — Titanic Dataset
========================================
Generates 10 publication-quality plots covering:
  - Survival rates by category
  - Age & Fare distributions
  - Correlation heatmap
  - Family size analysis
  - Feature comparisons

Usage:
    python visualize.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from clean import load_and_clean

# ─────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#2e3250",
    "axes.labelcolor":  "#c9d1e0",
    "xtick.color":      "#c9d1e0",
    "ytick.color":      "#c9d1e0",
    "text.color":       "#c9d1e0",
    "grid.color":       "#2e3250",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
    "legend.framealpha": 0.3,
    "legend.facecolor": "#1a1d27",
})

PALETTE  = ["#4cc9f0", "#f72585"]   # blue = survived, pink = died
ACCENT   = "#4cc9f0"
PINK     = "#f72585"
PURPLE   = "#7209b7"
ORANGE   = "#f4a261"

OUTPUT_DIR = "plots"


def save(fig, name: str) -> None:
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = f"{OUTPUT_DIR}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"   💾  saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Individual Plots
# ─────────────────────────────────────────────

def plot_survival_overview(df):
    """Bar chart: overall survival count."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["survived"].value_counts().sort_index()
    bars = ax.bar(["Did Not Survive", "Survived"], counts.values,
                  color=[PINK, ACCENT], width=0.5, edgecolor="none")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(val), ha="center", fontweight="bold", fontsize=12)
    ax.set_title("Overall Survival Count", fontweight="bold", pad=12)
    ax.set_ylabel("Passengers")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "01_survival_overview")


def plot_survival_by_sex(df):
    """Grouped bar: survival rate by sex."""
    fig, ax = plt.subplots(figsize=(6, 4))
    data = df.groupby("sex")["survived"].mean().reset_index()
    data["pct"] = data["survived"] * 100
    colors = [ACCENT if s == "female" else PINK for s in data["sex"]]
    bars = ax.bar(data["sex"].str.capitalize(), data["pct"],
                  color=colors, width=0.4, edgecolor="none")
    for bar, val in zip(bars, data["pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontweight="bold")
    ax.set_title("Survival Rate by Sex", fontweight="bold", pad=12)
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "02_survival_by_sex")


def plot_survival_by_class(df):
    """Stacked bar: survival rate by passenger class."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ct = df.groupby(["pclass", "survived"]).size().unstack(fill_value=0)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind="bar", stacked=True, ax=ax,
                color=[PINK, ACCENT], edgecolor="none", width=0.5)
    ax.set_title("Survival Rate by Passenger Class", fontweight="bold", pad=12)
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticklabels(["1st Class", "2nd Class", "3rd Class"], rotation=0)
    ax.legend(["Did Not Survive", "Survived"], loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "03_survival_by_class")


def plot_age_distribution(df):
    """Overlapping KDE: age distribution by survival."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for surv, color, label in [(0, PINK, "Did Not Survive"), (1, ACCENT, "Survived")]:
        subset = df[df["survived"] == surv]["age"].dropna()
        sns.kdeplot(subset, ax=ax, color=color, fill=True, alpha=0.35, linewidth=2, label=label)
    ax.axvline(df["age"].median(), color=ORANGE, linestyle="--", linewidth=1.5,
               label=f"Median age ({df['age'].median():.0f})")
    ax.set_title("Age Distribution by Survival", fontweight="bold", pad=12)
    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    save(fig, "04_age_distribution")


def plot_fare_distribution(df):
    """Histogram of fare with log-scale note."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["fare"], bins=40, color=PURPLE, edgecolor="none", alpha=0.85)
    ax.axvline(df["fare"].median(), color=ORANGE, linestyle="--", linewidth=1.5,
               label=f"Median (£{df['fare'].median():.1f})")
    ax.axvline(df["fare"].mean(), color=ACCENT, linestyle="--", linewidth=1.5,
               label=f"Mean (£{df['fare'].mean():.1f})")
    ax.set_title("Fare Distribution (after outlier capping)", fontweight="bold", pad=12)
    ax.set_xlabel("Fare (£)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    save(fig, "05_fare_distribution")


def plot_correlation_heatmap(df):
    """Correlation heatmap of numeric features."""
    num_cols = ["survived", "pclass", "age", "sibsp", "parch",
                "fare", "family_size", "is_alone", "sex_encoded", "embarked_encoded"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5,
                linecolor="#0f1117", ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=12)
    fig.tight_layout()
    save(fig, "06_correlation_heatmap")


def plot_age_band_survival(df):
    """Bar chart: survival rate by age band."""
    fig, ax = plt.subplots(figsize=(8, 4))
    order = ["Child", "Teen", "Young Adult", "Adult", "Senior"]
    data = (df.groupby("age_band", observed=True)["survived"]
              .mean()
              .reindex(order) * 100)
    colors = [ACCENT if v >= 50 else PINK for v in data.values]
    bars = ax.bar(data.index, data.values, color=colors, edgecolor="none", width=0.5)
    for bar, val in zip(bars, data.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax.axhline(50, color="white", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title("Survival Rate by Age Band", fontweight="bold", pad=12)
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 85)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "07_age_band_survival")


def plot_family_size(df):
    """Line + scatter: survival rate by family size."""
    fig, ax = plt.subplots(figsize=(8, 4))
    data = (df.groupby("family_size")["survived"]
              .agg(["mean", "count"])
              .reset_index())
    data["mean"] *= 100
    ax.plot(data["family_size"], data["mean"], color=ACCENT,
            linewidth=2.5, marker="o", markersize=8, zorder=3)
    for _, row in data.iterrows():
        ax.text(row["family_size"], row["mean"] + 2,
                f'n={int(row["count"])}', ha="center", fontsize=8, color="#aaaaaa")
    ax.axhline(50, color="white", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title("Survival Rate by Family Size", fontweight="bold", pad=12)
    ax.set_xlabel("Family Size (self + relatives)")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_xticks(data["family_size"])
    ax.set_ylim(0, 100)
    fig.tight_layout()
    save(fig, "08_family_size_survival")


def plot_embarkation(df):
    """Pie chart: passengers by embarkation port."""
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df["embarked"].value_counts()
    labels = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
    ax.pie(
        counts.values,
        labels=[labels.get(k, k) for k in counts.index],
        colors=[ACCENT, PURPLE, ORANGE],
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops=dict(edgecolor="#0f1117", linewidth=2),
        textprops=dict(color="#c9d1e0"),
    )
    ax.set_title("Passengers by Embarkation Port", fontweight="bold", pad=12)
    fig.tight_layout()
    save(fig, "09_embarkation_port")


def plot_class_age_boxplot(df):
    """Box plot: age distribution across passenger classes."""
    fig, ax = plt.subplots(figsize=(7, 5))
    class_data = [df[df["pclass"] == c]["age"].dropna().values for c in [1, 2, 3]]
    bp = ax.boxplot(class_data, patch_artist=True, widths=0.45,
                    medianprops=dict(color="#ffffff", linewidth=2),
                    whiskerprops=dict(color="#c9d1e0"),
                    capprops=dict(color="#c9d1e0"),
                    flierprops=dict(marker="o", color=PINK, alpha=0.4, markersize=4))
    for patch, color in zip(bp["boxes"], [ACCENT, PURPLE, ORANGE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
    ax.set_title("Age Distribution by Passenger Class", fontweight="bold", pad=12)
    ax.set_ylabel("Age")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "10_class_age_boxplot")


# ─────────────────────────────────────────────
# Dashboard (all plots in one figure)
# ─────────────────────────────────────────────

def plot_dashboard(df):
    """Combine key charts into a single dashboard image."""
    fig = plt.figure(figsize=(18, 12), facecolor="#0f1117")
    fig.suptitle("Titanic Dataset — Data Analysis Dashboard",
                 fontsize=18, fontweight="bold", color="#e0e0e0", y=0.98)

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.4)

    # 1. Survival overview
    ax1 = fig.add_subplot(gs[0, 0])
    counts = df["survived"].value_counts().sort_index()
    ax1.bar(["Died", "Survived"], counts.values, color=[PINK, ACCENT], width=0.5)
    ax1.set_title("Overall Survival", fontsize=10, fontweight="bold")
    ax1.set_facecolor("#1a1d27")

    # 2. Survival by sex
    ax2 = fig.add_subplot(gs[0, 1])
    data = df.groupby("sex")["survived"].mean() * 100
    ax2.bar(["Female", "Male"], [data.get("female", 0), data.get("male", 0)],
            color=[ACCENT, PINK], width=0.4)
    ax2.set_title("Survival by Sex (%)", fontsize=10, fontweight="bold")
    ax2.set_facecolor("#1a1d27")

    # 3. Survival by class
    ax3 = fig.add_subplot(gs[0, 2])
    ct = df.groupby(["pclass", "survived"]).size().unstack(fill_value=0)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind="bar", stacked=True, ax=ax3, color=[PINK, ACCENT],
                edgecolor="none", width=0.5, legend=False)
    ax3.set_title("Survival by Class (%)", fontsize=10, fontweight="bold")
    ax3.set_xticklabels(["1st", "2nd", "3rd"], rotation=0)
    ax3.set_facecolor("#1a1d27")

    # 4. Embarkation pie
    ax4 = fig.add_subplot(gs[0, 3])
    ec = df["embarked"].value_counts()
    ax4.pie(ec.values, labels=ec.index, colors=[ACCENT, PURPLE, ORANGE],
            autopct="%1.0f%%", textprops={"fontsize": 8, "color": "#c9d1e0"},
            wedgeprops={"edgecolor": "#0f1117"})
    ax4.set_title("Embarkation Port", fontsize=10, fontweight="bold")

    # 5. Age KDE
    ax5 = fig.add_subplot(gs[1, :2])
    for surv, color, label in [(0, PINK, "Died"), (1, ACCENT, "Survived")]:
        sns.kdeplot(df[df["survived"] == surv]["age"].dropna(),
                    ax=ax5, color=color, fill=True, alpha=0.35, linewidth=2, label=label)
    ax5.set_title("Age Distribution by Survival", fontsize=10, fontweight="bold")
    ax5.legend(fontsize=8)
    ax5.set_facecolor("#1a1d27")

    # 6. Fare histogram
    ax6 = fig.add_subplot(gs[1, 2:])
    ax6.hist(df["fare"], bins=35, color=PURPLE, alpha=0.85, edgecolor="none")
    ax6.axvline(df["fare"].median(), color=ORANGE, linestyle="--", linewidth=1.5)
    ax6.set_title("Fare Distribution", fontsize=10, fontweight="bold")
    ax6.set_facecolor("#1a1d27")

    # 7. Family size
    ax7 = fig.add_subplot(gs[2, :2])
    fam = df.groupby("family_size")["survived"].mean() * 100
    ax7.plot(fam.index, fam.values, color=ACCENT, linewidth=2.5, marker="o", markersize=7)
    ax7.axhline(50, color="white", linestyle="--", alpha=0.3)
    ax7.set_title("Survival Rate by Family Size", fontsize=10, fontweight="bold")
    ax7.set_facecolor("#1a1d27")

    # 8. Age band survival
    ax8 = fig.add_subplot(gs[2, 2:])
    order = ["Child", "Teen", "Young Adult", "Adult", "Senior"]
    ab = (df.groupby("age_band", observed=True)["survived"].mean().reindex(order) * 100)
    colors8 = [ACCENT if v >= 50 else PINK for v in ab.values]
    ax8.bar(ab.index, ab.values, color=colors8, edgecolor="none", width=0.5)
    ax8.set_title("Survival Rate by Age Band", fontsize=10, fontweight="bold")
    ax8.tick_params(axis="x", labelsize=8)
    ax8.set_facecolor("#1a1d27")

    for ax in fig.get_axes():
        ax.tick_params(colors="#c9d1e0")
        ax.spines[:].set_visible(False)

    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = f"{OUTPUT_DIR}/00_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"   💾  saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    df = load_and_clean(verbose=False)

    print("\n📊  Generating visualizations …")
    plot_survival_overview(df)
    plot_survival_by_sex(df)
    plot_survival_by_class(df)
    plot_age_distribution(df)
    plot_fare_distribution(df)
    plot_correlation_heatmap(df)
    plot_age_band_survival(df)
    plot_family_size(df)
    plot_embarkation(df)
    plot_class_age_boxplot(df)
    plot_dashboard(df)

    print(f"\n✅  All plots saved to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
