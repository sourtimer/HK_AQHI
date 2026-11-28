
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Paths

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "part3"
FIGURES = ROOT / "figures" / "part3"
FIGURES.mkdir(parents=True, exist_ok=True)

# Colours and global style

BLUE = "#376E78"          # Historical features
ORANGE = "#BF865B"        # Calendar group / selected once
HOUR_COLOR = "#648B9A"    # Hour features
MONTH_COLOR = "#A4BCB8"   # Month features

TEXT = "#27353C"
GRID = "#E5E9E9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": "#505B61",
    "ytick.color": "#505B61",
    "axes.edgecolor": "#B5BEC1",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def set_axes_style(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(
        axis=grid_axis,
        color=GRID,
        linewidth=0.7
    )
    ax.tick_params(
        axis="both",
        length=0,
        pad=7
    )


def heading_and_legend(fig, title, handles, labels):
    """Place title and legend above the plotting area."""

    fig.suptitle(
        title,
        x=0.105,
        y=0.965,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT
    )

    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.105, 0.912),
        ncol=2,
        frameon=False,
        fontsize=9.3,
        columnspacing=2.5,
        handlelength=2.2
    )

    fig.subplots_adjust(
        left=0.105,
        right=0.965,
        bottom=0.15,
        top=0.78
    )


# Load existing results

ridge = pd.read_csv(
    RESULTS / "ridge_refined_summary.csv"
)

lasso = pd.read_csv(
    RESULTS / "lasso_summary.csv"
)

ridge_cv = pd.read_csv(
    RESULTS / "ridge_refined_cv_results.csv"
)

lasso_cv = pd.read_csv(
    RESULTS / "lasso_cv_results.csv"
)

stability = pd.read_csv(
    RESULTS / "lasso_stability_summary.csv"
)

summary = pd.concat(
    [ridge, lasso],
    ignore_index=True
)

summary["Label"] = (
    summary["Model"] + " "
    + summary["Feature_Group"].map({
        "A_History": "A",
        "B_History_Calendar": "B"
    })
)

order = [
    "Ridge A",
    "Ridge B",
    "Lasso A",
    "Lasso B"
]

summary = summary.set_index("Label").loc[order]

# Figure 1: Cross-validation performance

fig, ax = plt.subplots(figsize=(9, 5.2))

x = np.arange(len(summary))
width = 0.32

bars1 = ax.bar(
    x - width / 2,
    summary["CV_MAE"],
    width,
    label="MAE",
    color=BLUE,
    edgecolor="none"
)

bars2 = ax.bar(
    x + width / 2,
    summary["CV_RMSE"],
    width,
    label="RMSE",
    color=ORANGE,
    edgecolor="none"
)

ax.set_xticks(x)
ax.set_xticklabels(order)

ax.set_ylabel(
    "Cross-validation error (AQHI units)"
)

ax.set_ylim(0, 0.38)

set_axes_style(ax, "y")

ax.bar_label(
    bars1,
    fmt="%.4f",
    padding=3,
    fontsize=8.5,
    color=TEXT
)

ax.bar_label(
    bars2,
    fmt="%.4f",
    padding=3,
    fontsize=8.5,
    color=TEXT
)

heading_and_legend(
    fig,
    "Ridge and Lasso: Cross-validation performance",
    [bars1, bars2],
    ["MAE", "RMSE"]
)

fig.savefig(
    FIGURES / "01_model_cv_comparison.png",
    bbox_inches="tight"
)

plt.close(fig)


# Figures 2 and 3: Regularization sensitivity

def plot_alpha_sensitivity(data, model, filename):

    fig, ax = plt.subplots(figsize=(9, 5.2))

    groups = [
        (
            "A_History",
            "History only",
            BLUE
        ),
        (
            "B_History_Calendar",
            "History + calendar",
            ORANGE
        )
    ]

    lines = []

    for group, label, color in groups:

        sub = data[
            data["Feature_Group"] == group
        ].sort_values("Alpha")

        line, = ax.plot(
            sub["Alpha"],
            sub["CV_MAE"],
            marker="o",
            markersize=4.4,
            linewidth=1.9,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=label,
            color=color
        )

        lines.append(line)

    ax.set_xscale("log")

    ax.set_xlabel(
        "Regularization strength (alpha)"
    )

    ax.set_ylabel(
        "Cross-validation MAE"
    )

    set_axes_style(ax, "both")

    heading_and_legend(
        fig,
        f"{model}: Regularization sensitivity",
        lines,
        [
            "History only",
            "History + calendar"
        ]
    )

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# Figure 2
plot_alpha_sensitivity(
    ridge_cv,
    "Ridge",
    "02_ridge_alpha_sensitivity.png"
)

# Figure 3
plot_alpha_sensitivity(
    lasso_cv,
    "Lasso",
    "03_lasso_alpha_sensitivity.png"
)

# Figure 4: Lasso feature selection stability

selected = stability[
    stability["Times_Selected"] > 0
].copy()

selected = selected.sort_values(
    ["Times_Selected", "Feature"],
    ascending=[True, True]
)

selected["Display"] = (
    selected["Feature"]
    .str.replace(
        "numeric__", "",
        regex=False
    )
    .str.replace(
        "calendar__", "",
        regex=False
    )
)


# Assign colours
def get_feature_color(feature, count):

    if count < 4:
        return ORANGE

    if "Month_" in feature:
        return MONTH_COLOR

    if "Hour_" in feature:
        return HOUR_COLOR

    return BLUE


colors = [
    get_feature_color(feature, count)
    for feature, count in zip(
        selected["Feature"],
        selected["Times_Selected"]
    )
]


# Create horizontal bar chart
fig, ax = plt.subplots(
    figsize=(9, 6.5)
)

bars = ax.barh(
    selected["Display"],
    selected["Times_Selected"],
    color=colors,
    height=0.68,
    edgecolor="none"
)

ax.set_xlim(0, 4.5)
ax.set_xticks([0, 1, 2, 3, 4])

ax.set_xlabel(
    "Number of training folds selected"
)

set_axes_style(ax, "x")


# Add selection frequency labels
for bar, count in zip(
    bars,
    selected["Times_Selected"]
):

    ax.text(
        count + 0.08,
        bar.get_y() + bar.get_height() / 2,
        f"{int(count)}/4",
        va="center",
        ha="left",
        fontsize=9,
        color=TEXT
    )


# Category legend
legend_handles = [
    Patch(
        facecolor=BLUE,
        label="Historical AQHI"
    ),
    Patch(
        facecolor=HOUR_COLOR,
        label="Reported hour"
    ),
    Patch(
        facecolor=MONTH_COLOR,
        label="Month"
    ),
    Patch(
        facecolor=ORANGE,
        label="Selected once"
    )
]


# Title
fig.suptitle(
    "Lasso: Feature selection stability",
    x=0.27,
    y=0.97,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=TEXT
)


# Legend outside the plotting area
fig.legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(0.27, 0.92),
    ncol=2,
    frameon=False,
    fontsize=9.3,
    columnspacing=2.0,
    handlelength=1.8,
    labelspacing=0.8
)


# Reserve space for long feature names and legend
fig.subplots_adjust(
    left=0.27,
    right=0.95,
    bottom=0.12,
    top=0.77
)


# Save Figure 4
fig.savefig(
    FIGURES / "04_lasso_feature_stability.png",
    bbox_inches="tight"
)

plt.close(fig)

print("=" * 55)
print("RESULT VISUALIZATION COMPLETED")
print("=" * 55)

for filename in [
    "01_model_cv_comparison.png",
    "02_ridge_alpha_sensitivity.png",
    "03_lasso_alpha_sensitivity.png",
    "04_lasso_feature_stability.png"
]:
    print("Saved:", FIGURES / filename)

print("\nFigure 4 category colours updated.")
print("All four figures generated successfully.")
