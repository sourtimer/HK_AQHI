"""Development-period cyclic spline models for one-hour-ahead AQHI prediction.

The independent July-August 2026 test set is deliberately neither read nor used.
All preprocessing is fitted inside each expanding-window training fold.
"""

import argparse
import json
import platform
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HISTORY = ["Lag_1", "Lag_24", "Lag_168", "Rolling_Mean_24"]
CALENDAR = ["Hour", "Weekday", "Month"]
PERSISTENCE = "Persistence"
HISTORY_OLS = "OLS (history)"
CALENDAR_OLS = "OLS (history + calendar)"
SPLINE_HOUR = "Spline (history + hour)"
SPLINE_ALL = "Spline (history + all calendar)"
MODEL_ORDER = [PERSISTENCE, HISTORY_OLS, CALENDAR_OLS, SPLINE_HOUR, SPLINE_ALL]
FEATURE_GROUPS = {
    PERSISTENCE: "Lag_1_Only",
    HISTORY_OLS: "F0_History",
    CALENDAR_OLS: "F4_History_All",
    SPLINE_HOUR: "S1_History_HourSpline",
    SPLINE_ALL: "S4_History_AllSpline",
}
COLORS = {
    PERSISTENCE: "#555555",
    HISTORY_OLS: "#22738c",
    CALENDAR_OLS: "#b04d28",
    SPLINE_HOUR: "#6a51a3",
    SPLINE_ALL: "#238b45",
}
FOLD_COUNT = 4
VALIDATION_ROWS = 720
KNOT_GRID = [4, 6, 8, 10]
SPLINE_DEGREE = 3


def load_development(path):
    """Load and audit the common development grid without modifying it."""
    frame = pd.read_csv(path, parse_dates=["Date"])
    grid = pd.MultiIndex.from_product(
        [pd.date_range("2025-07-01", "2026-06-30"), range(1, 25)],
        names=["Date", "Hour"],
    )
    if (
        not pd.MultiIndex.from_frame(frame[["Date", "Hour"]]).equals(grid)
        or not np.array_equal(frame["Time_Index"], np.arange(len(grid)))
        or not frame["Dataset_Split"].eq("Development").all()
        or not frame["Station"].eq("Central/Western").all()
    ):
        raise ValueError("Use the original, chronologically sorted development CSV.")
    expected = {
        "Lag_1": frame["AQHI"].shift(1),
        "Lag_24": frame["AQHI"].shift(24),
        "Lag_168": frame["AQHI"].shift(168),
        "Rolling_Mean_24": frame["AQHI"].shift(1).rolling(24, min_periods=24).mean(),
        "Weekday": frame["Date"].dt.dayofweek,
        "Month": frame["Date"].dt.month,
    }
    for column, values in expected.items():
        np.testing.assert_allclose(frame[column], values, equal_nan=True, err_msg=f"Invalid {column}")
    # Deterministic, unlearned calendar transforms are safe to construct once.
    frame["Hour_Position"] = frame["Hour"] - 1
    month_angle = 2 * np.pi * frame["Month"] / 12
    frame["Month_sin"] = np.sin(month_angle)
    frame["Month_cos"] = np.cos(month_angle)
    return frame


def common_rows(frame):
    return frame.dropna(subset=["AQHI", *HISTORY, *CALENDAR]).copy()


def calendar_design(frame):
    """Exactly reproduce Part2's F4 linear calendar encoding."""
    month_angle = 2 * np.pi * frame["Month"] / 12
    design = frame[HISTORY].assign(
        Month_sin=np.sin(month_angle), Month_cos=np.cos(month_angle)
    )
    categories = pd.DataFrame(
        {
            "Hour": pd.Categorical(frame["Hour"], categories=range(1, 25)),
            "Weekday": pd.Categorical(frame["Weekday"], categories=range(7)),
        },
        index=frame.index,
    )
    indicators = pd.get_dummies(categories, drop_first=True, dtype=float)
    return pd.concat([design, indicators], axis=1)


def spline_model(n_knots, all_calendar):
    """Build an OLS spline pipeline; fixed knots span a full 24-hour cycle."""
    hour_pipeline = SplineTransformer(
        n_knots=n_knots,
        degree=SPLINE_DEGREE,
        knots=np.linspace(0, 24, n_knots).reshape(-1, 1),
        extrapolation="periodic",
        include_bias=False,
    )
    if all_calendar:
        preprocessor = ColumnTransformer(
            [
                ("history", "passthrough", HISTORY),
                ("hour", hour_pipeline, ["Hour_Position"]),
                (
                    "weekday",
                    OneHotEncoder(categories=[list(range(7))], drop="first", sparse_output=False),
                    ["Weekday"],
                ),
                ("month_cycle", "passthrough", ["Month_sin", "Month_cos"]),
            ],
            verbose_feature_names_out=True,
        )
    else:
        preprocessor = ColumnTransformer(
            [("history", "passthrough", HISTORY), ("hour", hour_pipeline, ["Hour_Position"])],
            verbose_feature_names_out=True,
        )
    return Pipeline([("features", preprocessor), ("regression", LinearRegression())])


def fit_all_models(train, knot_choices):
    train = common_rows(train)
    return {
        HISTORY_OLS: LinearRegression().fit(train[HISTORY], train["AQHI"]),
        CALENDAR_OLS: LinearRegression().fit(calendar_design(train), train["AQHI"]),
        SPLINE_HOUR: spline_model(knot_choices[SPLINE_HOUR], False).fit(train, train["AQHI"]),
        SPLINE_ALL: spline_model(knot_choices[SPLINE_ALL], True).fit(train, train["AQHI"]),
    }


def predict_all(models, frame):
    return pd.DataFrame(
        {
            PERSISTENCE: frame["Lag_1"].to_numpy(),
            HISTORY_OLS: models[HISTORY_OLS].predict(frame[HISTORY]),
            CALENDAR_OLS: models[CALENDAR_OLS].predict(calendar_design(frame)),
            SPLINE_HOUR: models[SPLINE_HOUR].predict(frame),
            SPLINE_ALL: models[SPLINE_ALL].predict(frame),
        },
        index=frame.index,
    )


def error_metrics(actual, predicted):
    residual = actual - predicted
    return {
        "N": int(len(actual)),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "Mean_Residual": float(np.mean(residual)),
    }


def evaluate_configuration(complete, n_knots, all_calendar):
    """Evaluate one fixed spline specification on the four shared outer folds."""
    splitter = TimeSeriesSplit(n_splits=FOLD_COUNT, test_size=VALIDATION_ROWS)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(complete), 1):
        train, valid = complete.iloc[train_idx], complete.iloc[valid_idx]
        model = spline_model(n_knots, all_calendar).fit(train, train["AQHI"])
        predicted = model.predict(valid)
        rows.append({"Fold": fold, **error_metrics(valid["AQHI"], predicted)})
    fold_frame = pd.DataFrame(rows)
    return {
        "Calendar_Scope": "All" if all_calendar else "Hour only",
        "N_Knots": n_knots,
        "Degree": SPLINE_DEGREE,
        "CV_MAE": fold_frame["MAE"].mean(),
        "CV_RMSE": fold_frame["RMSE"].mean(),
        "Max_Fold_MAE": fold_frame["MAE"].max(),
    }


def select_knots(complete):
    tuning = pd.DataFrame(
        [
            evaluate_configuration(complete, knots, all_calendar)
            for all_calendar in [False, True]
            for knots in KNOT_GRID
        ]
    ).sort_values(["Calendar_Scope", "N_Knots"], ignore_index=True)
    choices = {}
    for all_calendar, model_name in [(False, SPLINE_HOUR), (True, SPLINE_ALL)]:
        candidates = tuning.loc[tuning["Calendar_Scope"].eq("All" if all_calendar else "Hour only")]
        # Primary selection: MAE; RMSE and then lower complexity break exact ties.
        best = candidates.sort_values(["CV_MAE", "CV_RMSE", "N_Knots"]).iloc[0]
        choices[model_name] = int(best["N_Knots"])
    return tuning, choices


def validate(complete, knot_choices):
    splitter = TimeSeriesSplit(n_splits=FOLD_COUNT, test_size=VALIDATION_ROWS)
    fold_results, fold_predictions = [], []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(complete), 1):
        train, valid = complete.iloc[train_idx], complete.iloc[valid_idx]
        models = fit_all_models(train, knot_choices)
        outputs = predict_all(models, valid)
        result = valid[["Time_Index", "Date", "Hour", "AQHI", "Lag_1"]].join(outputs)
        result.insert(0, "Fold", fold)
        fold_predictions.append(result)
        for model_name in MODEL_ORDER:
            metrics = error_metrics(valid["AQHI"].to_numpy(), outputs[model_name].to_numpy())
            fold_results.append(
                {
                    "Model": model_name,
                    "Feature_Group": FEATURE_GROUPS[model_name],
                    "Fold": fold,
                    "N_Knots": knot_choices.get(model_name, np.nan),
                    **metrics,
                    "Train_Start": train["Date"].iat[0].date(),
                    "Train_End": train["Date"].iat[-1].date(),
                    "Train_N": len(train),
                    "Validation_Start": valid["Date"].iat[0].date(),
                    "Validation_End": valid["Date"].iat[-1].date(),
                    "Validation_Start_Index": int(valid["Time_Index"].iat[0]),
                    "Validation_End_Index": int(valid["Time_Index"].iat[-1]),
                }
            )
    return pd.DataFrame(fold_results), pd.concat(fold_predictions, ignore_index=True)


def format_predictions(predictions):
    keys = ["Fold", "Time_Index", "Date", "Hour", "Actual"]
    long = predictions.rename(columns={"AQHI": "Actual"}).melt(
        id_vars=keys, value_vars=MODEL_ORDER, var_name="Model", value_name="Predicted"
    )
    long["Feature_Group"] = long["Model"].map(FEATURE_GROUPS)
    long["Absolute_Error"] = (long["Actual"] - long["Predicted"]).abs()
    return long[["Model", "Feature_Group", *keys, "Predicted", "Absolute_Error"]]


def change_diagnostics(out_of_fold):
    rows = []
    change = out_of_fold["AQHI"] - out_of_fold["Lag_1"]
    for label, mask in {"Falls": change < 0, "Unchanged": change == 0, "Rises": change > 0}.items():
        for model_name in MODEL_ORDER:
            subset = out_of_fold.loc[mask]
            rows.append(
                {
                    "Observed_Change": label,
                    "Model": model_name,
                    **error_metrics(subset["AQHI"], subset[model_name]),
                }
            )
    return pd.DataFrame(rows)


def hourly_diagnostics(out_of_fold):
    rows = []
    for hour, subset in out_of_fold.groupby("Hour"):
        for model_name in [HISTORY_OLS, CALENDAR_OLS, SPLINE_HOUR, SPLINE_ALL]:
            rows.append(
                {
                    "Hour": int(hour),
                    "Model": model_name,
                    **error_metrics(subset["AQHI"], subset[model_name]),
                }
            )
    return pd.DataFrame(rows)


def hourly_effect(model, train, all_calendar):
    grid = pd.DataFrame({"Hour": np.arange(1, 25)})
    for feature in HISTORY:
        grid[feature] = train[feature].median()
    grid["Weekday"] = 0
    grid["Month"] = 6
    grid["Hour_Position"] = grid["Hour"] - 1
    grid["Month_sin"] = np.sin(2 * np.pi * grid["Month"] / 12)
    grid["Month_cos"] = np.cos(2 * np.pi * grid["Month"] / 12)
    predicted = model.predict(grid)
    effect = predicted - predicted.mean()
    observed = train.groupby("Hour")["AQHI"].agg(["mean", "count"]).reindex(range(1, 25))
    return pd.DataFrame(
        {
            "Hour": grid["Hour"],
            "Calendar_Scope": "All" if all_calendar else "Hour only",
            "Fitted_Hour_Effect_Centered": effect,
            "Other_Features": "History at training medians; Weekday=Monday; Month=June",
            "Observed_Hour_Mean": observed["mean"].to_numpy(),
            "Observed_N": observed["count"].to_numpy(),
        }
    )


def save_figures(out_of_fold, folds, tuning, hourly, effects, chosen, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.axisbelow": True,
            "font.size": 10,
        }
    )
    summary = folds.groupby("Model", sort=False)[["MAE", "RMSE"]].mean().reindex(MODEL_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")
    x = np.arange(len(MODEL_ORDER))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.bar(x, summary[metric], color=[COLORS[m] for m in MODEL_ORDER], width=0.72)
        ax.set_xticks(x, ["Persistence", "OLS\nhistory", "OLS\ncalendar", "Spline\nhour", "Spline\nall"])
        ax.set_ylabel(f"Mean four-fold {metric} (AQHI points)")
        for i, value in enumerate(summary[metric]):
            ax.text(i, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, summary[metric].max() * 1.16)
    fig.savefig(directory / "01_cv_model_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.8, 4.3), layout="constrained")
    for scope, marker in [("Hour only", "o"), ("All", "s")]:
        subset = tuning.loc[tuning["Calendar_Scope"].eq(scope)]
        ax.plot(subset["N_Knots"], subset["CV_MAE"], marker=marker, label=scope)
    for model_name, color in [(SPLINE_HOUR, "#6a51a3"), (SPLINE_ALL, "#238b45")]:
        knots = chosen[model_name]
        ax.axvline(knots, color=color, alpha=0.2, linewidth=1)
    ax.set(xlabel="Number of knots spanning the 24-hour cycle", ylabel="Mean four-fold MAE", xticks=KNOT_GRID)
    ax.legend(title="Calendar terms", frameon=False)
    fig.savefig(directory / "02_spline_complexity_selection.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.4), sharex=True, layout="constrained")
    for ax, scope, color in zip(axes, ["Hour only", "All"], ["#6a51a3", "#238b45"]):
        subset = effects.loc[effects["Calendar_Scope"].eq(scope)]
        ax2 = ax.twinx()
        ax2.plot(subset["Hour"], subset["Observed_Hour_Mean"], color="#999999", alpha=0.45, linewidth=1.2, label="Observed hourly mean")
        ax2.set_ylabel("Observed mean AQHI", color="#777777")
        ax2.grid(False)
        ax.plot(subset["Hour"], subset["Fitted_Hour_Effect_Centered"], color=color, linewidth=2.1, label="Centered fitted hour contribution")
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_ylabel("Model contribution (AQHI points)")
        ax.set_title(f"Periodic spline: {scope.lower()} calendar terms")
        lines = ax.get_lines()[:1] + ax2.get_lines()
        ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left")
    axes[-1].set(xlabel="Original report hour label", xticks=range(1, 25, 2))
    fig.savefig(directory / "03_nonlinear_hour_patterns.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")
    for model_name in [CALENDAR_OLS, SPLINE_ALL]:
        subset = hourly.loc[hourly["Model"].eq(model_name)]
        axes[0].plot(subset["Hour"], subset["Mean_Residual"], marker="o", markersize=3, label=model_name, color=COLORS[model_name])
        axes[1].plot(subset["Hour"], subset["MAE"], marker="o", markersize=3, label=model_name, color=COLORS[model_name])
    axes[0].axhline(0, color="#555555", linewidth=0.8)
    axes[0].set_ylabel("Mean residual (observed - forecast)")
    axes[1].set_ylabel("MAE (AQHI points)")
    for ax in axes:
        ax.set(xlabel="Original report hour label", xticks=range(1, 25, 2))
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.savefig(directory / "04_error_by_hour.png", dpi=200, facecolor="white")
    plt.close(fig)

    recent = out_of_fold.loc[out_of_fold["Fold"].eq(FOLD_COUNT)].set_index("Time_Index")
    first_hour = int(recent.index[0])
    timeline = pd.RangeIndex(first_hour, first_hour + 7 * 24)
    recent = recent.reindex(timeline)
    day_labels = recent.loc[recent["Hour"].eq(1), "Date"]
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    ax.plot(timeline, recent["AQHI"], color="#111111", linewidth=1.9, label="Observed AQHI")
    for model_name in [PERSISTENCE, CALENDAR_OLS, SPLINE_ALL]:
        ax.plot(timeline, recent[model_name], color=COLORS[model_name], linewidth=1.1, linestyle="--", label=model_name)
    ax.set_xticks(day_labels.index, day_labels.dt.strftime("%d %b"))
    ax.set(xlabel="Reported date (hour label 1)", ylabel="AQHI", xlim=(timeline[0], timeline[-1]))
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1), fontsize=8.5)
    fig.savefig(directory / "05_one_week_forecasts.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "data/processed/aqhi_development.csv", help="aqhi_development.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    frame = load_development(args.data)
    complete = common_rows(frame)
    tuning, chosen = select_knots(complete)
    folds, out_of_fold = validate(complete, chosen)
    summary = (
        folds.groupby("Model", sort=False)[["MAE", "RMSE"]]
        .mean()
        .rename(columns={"MAE": "CV_MAE", "RMSE": "CV_RMSE"})
        .reindex(MODEL_ORDER)
        .reset_index()
    )
    summary.insert(1, "Feature_Group", summary["Model"].map(FEATURE_GROUPS))
    summary["N_Knots"] = summary["Model"].map(chosen)
    summary["Samples"] = len(complete)
    summary["CV_Folds"] = FOLD_COUNT

    results = args.out / "results" / "part4"
    models_dir = args.out / "models" / "part4"
    results.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    final_models = fit_all_models(complete, chosen)
    effects = pd.concat(
        [
            hourly_effect(final_models[SPLINE_HOUR], complete, False),
            hourly_effect(final_models[SPLINE_ALL], complete, True),
        ],
        ignore_index=True,
    )
    tables = {
        "development_input_audit.csv": frame[["AQHI", *HISTORY, *CALENDAR]].isna().sum().rename("Missing_Grid_Rows").rename_axis("Column").reset_index(),
        "spline_tuning_results.csv": tuning,
        "selected_spline_parameters.csv": pd.DataFrame(
            [{"Model": name, "N_Knots": knots, "Degree": SPLINE_DEGREE, "Knot_Range": "0-24 hours", "Extrapolation": "periodic"} for name, knots in chosen.items()]
        ),
        "forward_fold_metrics.csv": folds,
        "model_cv_summary.csv": summary,
        "model_cv_predictions.csv": format_predictions(out_of_fold),
        "residuals_by_observed_change.csv": change_diagnostics(out_of_fold),
        "error_by_hour.csv": hourly_diagnostics(out_of_fold),
        "fitted_hour_effects.csv": effects,
    }
    for name, table in tables.items():
        table.to_csv(results / name, index=False)

    manifest_rows = []
    for model_name, filename in [(SPLINE_HOUR, "spline_history_hour.joblib"), (SPLINE_ALL, "spline_history_all.joblib")]:
        joblib.dump(final_models[model_name], models_dir / filename)
        reloaded = joblib.load(models_dir / filename)
        check = complete.iloc[:20]
        np.testing.assert_allclose(reloaded.predict(check), final_models[model_name].predict(check), rtol=0, atol=1e-12)
        manifest_rows.append(
            {
                "Model": model_name,
                "Feature_Group": FEATURE_GROUPS[model_name],
                "Model_File": filename,
                "N_Knots": chosen[model_name],
                "Degree": SPLINE_DEGREE,
                "Training_Rows": len(complete),
                "Training_Start": complete["Date"].min().date(),
                "Training_End": complete["Date"].max().date(),
                "Reload_Prediction_Check": "PASS",
            }
        )
    pd.DataFrame(manifest_rows).to_csv(models_dir / "model_manifest.csv", index=False)
    save_figures(out_of_fold, folds, tuning, hourly_diagnostics(out_of_fold), effects, chosen, args.out / "figures" / "part4")
    environment = {
        "Python": platform.python_version(),
        "Platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (results / "model_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(f"Development grid: {len(frame):,}; complete common rows: {len(complete):,}")
    print("Selected knots:", chosen)
    print(summary.to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
