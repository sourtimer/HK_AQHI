
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration

# Figure selection

FIGURES_TO_RUN = ["all"]

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "aqhi_cleaned_long.csv"
FIGURE_DIR = BASE_DIR / "figures" / "part1"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

STATIONS = ["Central", "Central/Western", "Tap Mun"]

COLORS = {
    "Central": "#3478B7",
    "Central/Western": "#E28A45",
    "Tap Mun": "#40966B"
}

WEEKDAY_LABELS = [
    "Mon", "Tue", "Wed", "Thu",
    "Fri", "Sat", "Sun"
]

sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=1.05
)

# Load data

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])
df["Weekday"] = df["Date"].dt.dayofweek
df["YearMonth"] = df["Date"].dt.strftime("%Y-%m")

# Common save function

def save_figure(filename):
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {filename}")


# Figure 1: Violin plot

def plot_distribution():

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.violinplot(
        data=df,
        x="Station",
        y="AQHI",
        order=STATIONS,
        hue="Station",
        hue_order=STATIONS,
        palette=COLORS,
        inner="quartile",
        cut=0,
        legend=False,
        ax=ax
    )

    ax.set_title("AQHI Distribution by Station")
    ax.set_xlabel("Monitoring Station")
    ax.set_ylabel("AQHI")

    fig.tight_layout()
    save_figure("01_aqhi_distribution.png")


# Figure 2: Hourly line chart

def plot_hourly():

    hourly = (
        df.groupby(["Station", "Hour"], as_index=False)
        ["AQHI"].mean()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.lineplot(
        data=hourly,
        x="Hour",
        y="AQHI",
        hue="Station",
        hue_order=STATIONS,
        palette=COLORS,
        marker="o",
        ax=ax
    )

    ax.set_title("Average AQHI by Hour of Day")
    ax.set_xlabel("Reported Hour (1-24)")
    ax.set_ylabel("Mean AQHI")
    ax.set_xticks(range(1, 25, 2))

    ax.legend(
        title="Station",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=False
    )

    fig.tight_layout()
    save_figure("02_hourly_pattern.png")


# Figure 3: Weekly grouped bar chart

def plot_weekly():

    weekly = (
        df.groupby(["Station", "Weekday"], as_index=False)
        ["AQHI"].mean()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=weekly,
        x="Weekday",
        y="AQHI",
        hue="Station",
        hue_order=STATIONS,
        palette=COLORS,
        errorbar=None,
        ax=ax
    )

    ax.set_title("Average AQHI by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Mean AQHI")

    ax.set_xticks(range(7))
    ax.set_xticklabels(WEEKDAY_LABELS)

    ax.legend(
        title="Station",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=False
    )

    fig.tight_layout()
    save_figure("03_weekly_pattern.png")


# Figure 4: Monthly line chart

def plot_monthly():

    monthly = (
        df.groupby(["Station", "YearMonth"], as_index=False)
        ["AQHI"].mean()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.lineplot(
        data=monthly,
        x="YearMonth",
        y="AQHI",
        hue="Station",
        hue_order=STATIONS,
        palette=COLORS,
        marker="o",
        ax=ax
    )

    ax.set_title("Monthly Average AQHI")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Mean AQHI")

    ax.tick_params(axis="x", rotation=45)

    ax.legend(
        title="Station",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        frameon=False
    )

    fig.tight_layout()
    save_figure("04_monthly_pattern.png")


# Figure 5: Separate station heatmaps

def plot_heatmaps():

    for station in STATIONS:

        station_df = df[df["Station"] == station]

        heatmap_data = station_df.pivot_table(
            index="Weekday",
            columns="Hour",
            values="AQHI",
            aggfunc="mean"
        )

        heatmap_data = heatmap_data.reindex(
            index=range(7),
            columns=range(1, 25)
        )

        fig, ax = plt.subplots(figsize=(11, 5))

        sns.heatmap(
            heatmap_data,
            cmap="YlOrRd",
            vmin=2.0,
            vmax=4.5,
            cbar=True,
            cbar_kws={
                "label": "Mean AQHI",
                "pad": 0.03
            },
            ax=ax
        )

        ax.set_title(
            f"Hourly AQHI Heatmap - {station}"
        )
        ax.set_xlabel("Reported Hour (1-24)")
        ax.set_ylabel("Day of Week")

        ax.set_yticks(
            [i + 0.5 for i in range(7)]
        )
        ax.set_yticklabels(
            WEEKDAY_LABELS,
            rotation=0
        )

        ax.tick_params(axis="x", rotation=0)

        filename = (
            "05_heatmap_"
            + station.lower()
            .replace("/", "_")
            .replace(" ", "_")
            + ".png"
        )

        fig.tight_layout()
        save_figure(filename)


# Run selected figures

PLOT_FUNCTIONS = {
    "distribution": plot_distribution,
    "hourly": plot_hourly,
    "weekly": plot_weekly,
    "monthly": plot_monthly,
    "heatmap": plot_heatmaps
}

def main():

    selected = (
        list(PLOT_FUNCTIONS)
        if "all" in FIGURES_TO_RUN
        else FIGURES_TO_RUN
    )

    for name in selected:

        if name not in PLOT_FUNCTIONS:
            raise ValueError(
                f"Unknown figure type: {name}"
            )

        print(f"Generating: {name}")
        PLOT_FUNCTIONS[name]()

    print("\nSelected figures generated successfully!")


if __name__ == "__main__":
    main()
