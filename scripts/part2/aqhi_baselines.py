"""Fit and diagnose one-hour-ahead AQHI baselines on the development period."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

HISTORY = ["Lag_1", "Lag_24", "Lag_168", "Rolling_Mean_24"]
CALENDAR = ["Hour", "Weekday", "Month"]
PERSISTENCE = "Persistence"
HISTORY_OLS = "OLS (history)"
CALENDAR_OLS = "OLS (history + calendar)"
MODEL_NAMES = [PERSISTENCE, HISTORY_OLS, CALENDAR_OLS]
FEATURE_GROUPS = {
    PERSISTENCE: "Lag_1_Only",
    HISTORY_OLS: "F0_History",
    CALENDAR_OLS: "F4_History_All",
}
COLORS = dict(zip(MODEL_NAMES, ["#555555", "#22738c", "#b04d28"]))
FOLD_COUNT = 4
VALIDATION_ROWS = 720


def load_development(path):
    """Validate and return the first member's unfiltered development grid."""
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

    target = frame["AQHI"]
    expected = {
        "Lag_1": target.shift(1),
        "Lag_24": target.shift(24),
        "Lag_168": target.shift(168),
        "Rolling_Mean_24": target.shift(1).rolling(24, min_periods=24).mean(),
        "Weekday": frame["Date"].dt.dayofweek,
        "Month": frame["Date"].dt.month,
    }
    for column, values in expected.items():
        np.testing.assert_allclose(
            frame[column], values, equal_nan=True, err_msg=f"Invalid {column}"
        )
    return frame


def common_rows(frame):
    """Return rows eligible for all three models and both error metrics."""
    return frame.dropna(subset=["AQHI", *HISTORY, *CALENDAR]).copy()


def calendar_design(frame):
    """Encode the same calendar features as the F4 Ridge and Lasso models."""
    month_angle = 2 * np.pi * frame["Month"] / 12
    design = frame[HISTORY].assign(
        Month_sin=np.sin(month_angle),
        Month_cos=np.cos(month_angle),
    )
    categories = pd.DataFrame(
        {"Hour": pd.Categorical(frame["Hour"], categories=range(1, 25)),
         "Weekday": pd.Categorical(frame["Weekday"], categories=range(7))},
        index=frame.index,
    )
    indicators = pd.get_dummies(categories, drop_first=True, dtype=float)
    return pd.concat([design, indicators], axis=1)


def fit_models(train):
    """Fit both OLS specifications on the same complete training rows."""
    train = common_rows(train)
    return {
        HISTORY_OLS: LinearRegression().fit(train[HISTORY], train["AQHI"]),
        CALENDAR_OLS: LinearRegression().fit(calendar_design(train), train["AQHI"]),
    }


def predict_models(models, frame):
    """Predict AQHI for rows with complete predictors, in the supplied order."""
    return pd.DataFrame(
        {
            PERSISTENCE: frame["Lag_1"],
            HISTORY_OLS: models[HISTORY_OLS].predict(frame[HISTORY]),
            CALENDAR_OLS: models[CALENDAR_OLS].predict(calendar_design(frame)),
        },
        index=frame.index,
    )


def metrics(predictions):
    errors = predictions[MODEL_NAMES].rsub(predictions["AQHI"], axis=0)
    return pd.DataFrame(
        {
            "Model": MODEL_NAMES,
            "N": len(predictions),
            "MAE": errors.abs().mean().to_numpy(),
            "RMSE": np.sqrt(errors.pow(2).mean()).to_numpy(),
            "Mean_Residual": errors.mean().to_numpy(),
        }
    )


def validate(frame):
    complete = common_rows(frame)
    splitter = TimeSeriesSplit(n_splits=FOLD_COUNT, test_size=VALIDATION_ROWS)
    fold_results = []
    fold_predictions = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(complete), 1):
        train = complete.iloc[train_idx]
        valid = complete.iloc[valid_idx]
        outputs = predict_models(fit_models(train), valid)
        result = valid[["Time_Index", "Date", "Hour", "AQHI", "Lag_1"]].join(outputs)
        result.insert(0, "Fold", fold)
        fold_predictions.append(result)
        fold_results.append(
            metrics(result).assign(
                Fold=fold,
                Train_Start=train["Date"].iat[0].date(),
                Train_End=train["Date"].iat[-1].date(),
                Train_N=len(train),
                Train_End_Index=train["Time_Index"].iat[-1],
                Validation_Start=valid["Date"].iat[0].date(),
                Validation_End=valid["Date"].iat[-1].date(),
                Validation_Start_Index=valid["Time_Index"].iat[0],
                Validation_End_Index=valid["Time_Index"].iat[-1],
            )
        )
    folds = pd.concat(fold_results, ignore_index=True)
    out_of_fold = pd.concat(fold_predictions, ignore_index=True)
    return folds, out_of_fold


def format_predictions(predictions):
    """Return one row per forecasting model and hourly observation."""
    keys = ["Time_Index", "Date", "Hour", "Actual"]
    if "Fold" in predictions:
        keys.insert(0, "Fold")
    long = predictions.rename(columns={"AQHI": "Actual"}).melt(
        id_vars=keys, value_vars=MODEL_NAMES, var_name="Model", value_name="Predicted"
    )
    long["Feature_Group"] = long["Model"].map(FEATURE_GROUPS)
    long["Absolute_Error"] = (long["Actual"] - long["Predicted"]).abs()
    return long[["Model", "Feature_Group", *keys, "Predicted", "Absolute_Error"]]


def diagnostics(out_of_fold):
    actual = out_of_fold["AQHI"]
    residuals = out_of_fold[MODEL_NAMES].rsub(actual, axis=0)
    full_index = pd.RangeIndex(
        out_of_fold["Time_Index"].min(), out_of_fold["Time_Index"].max() + 1
    )
    residuals_by_hour = residuals.set_axis(out_of_fold["Time_Index"]).reindex(full_index)
    autocorrelations = []
    for lag in range(1, 49):
        previous = residuals_by_hour.shift(lag)
        for model in MODEL_NAMES:
            valid_pairs = residuals_by_hour[model].notna() & previous[model].notna()
            autocorrelations.append(
                {
                    "Lag_Hours": lag,
                    "Model": model,
                    "Pairs": int(valid_pairs.sum()),
                    "Correlation": residuals_by_hour[model].corr(previous[model]),
                }
            )

    change = actual - out_of_fold["Lag_1"]
    changes = []
    for label, mask in {
        "Falls": change < 0,
        "Unchanged": change == 0,
        "Rises": change > 0,
    }.items():
        changes.append(metrics(out_of_fold.loc[mask]).assign(Observed_Change=label))
    return pd.DataFrame(autocorrelations), pd.concat(changes, ignore_index=True)


def save_figures(out_of_fold, folds, acf, changes, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.spines.top": False,
         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22,
         "axes.axisbelow": True, "font.size": 10}
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        for model in MODEL_NAMES:
            rows = folds.loc[folds["Model"].eq(model)]
            ax.plot(rows["Fold"], rows[metric], "o-", color=COLORS[model], label=model)
        ax.set(xlabel="Forward validation fold", ylabel=f"{metric} (AQHI points)",
               xticks=range(1, FOLD_COUNT + 1))
    axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.savefig(directory / "01_forward_validation.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.8, 3.9), layout="constrained")
    for model in MODEL_NAMES:
        rows = acf.loc[acf["Model"].eq(model)]
        ax.plot(rows["Lag_Hours"], rows["Correlation"], color=COLORS[model], label=model)
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set(xlabel="Time between residuals (hours)", ylabel="Residual correlation",
           xticks=[1, 6, 12, 18, 24, 30, 36, 42, 48])
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    fig.savefig(directory / "02_residual_autocorrelation.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.8, 4.4), layout="constrained")
    x = np.arange(changes["Observed_Change"].nunique())
    for i, model in enumerate(MODEL_NAMES):
        rows = changes.loc[changes["Model"].eq(model)]
        ax.bar(x + (i - 1) * 0.24, rows["Mean_Residual"], width=0.24,
               color=COLORS[model], label=model)
    labels = [f"{label}\n(n={n:,})" for label, n in zip(rows["Observed_Change"], rows["N"])]
    ax.set(xticks=x, xticklabels=labels, xlabel="Observed AQHI change from previous hour",
           ylabel="Mean residual (observed − forecast)")
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.5)
    fig.savefig(directory / "03_residuals_by_aqhi_change.png", dpi=180, facecolor="white")
    plt.close(fig)

    # Plot the first seven days of the last fold by a fixed rule.
    recent = out_of_fold.loc[out_of_fold["Fold"].eq(FOLD_COUNT)].set_index("Time_Index")
    first_hour = int(recent.index[0])
    timeline = pd.RangeIndex(first_hour, first_hour + 7 * 24)
    recent = recent.reindex(timeline)
    day_labels = recent.loc[recent["Hour"].eq(1), "Date"]
    fig, ax = plt.subplots(figsize=(10.5, 4), layout="constrained")
    ax.plot(timeline, recent["AQHI"], color="#111111", lw=1.9, label="Observed AQHI")
    for model in MODEL_NAMES:
        ax.plot(timeline, recent[model], color=COLORS[model], lw=1.1,
                linestyle="--", label=model)
    ax.set_xticks(day_labels.index, day_labels.dt.strftime("%d %b"))
    ax.set(xlabel="Reported date (hour label 1)", ylabel="AQHI")
    ax.set_xlim(timeline[0], timeline[-1])
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1), fontsize=8.5)
    fig.savefig(directory / "04_one_week_forecasts.png", dpi=180, facecolor="white")
    plt.close(fig)


def save_coefficients(models, path):
    rows = []
    for name, model in models.items():
        rows.append({"Model": name, "Term": "Intercept", "Coefficient": model.intercept_})
        rows.extend(
            {"Model": name, "Term": term, "Coefficient": value}
            for term, value in zip(model.feature_names_in_, model.coef_)
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "data/processed/aqhi_development.csv", help="aqhi_development.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    frame = load_development(args.data)
    folds, out_of_fold = validate(frame)
    summary = (folds.groupby("Model", sort=False)[["MAE", "RMSE"]].mean()
               .rename(columns={"MAE": "CV_MAE", "RMSE": "CV_RMSE"}).reset_index())
    summary.insert(1, "Feature_Group", summary["Model"].map(FEATURE_GROUPS))
    summary = summary.assign(Samples=len(common_rows(frame)), CV_Folds=FOLD_COUNT)
    acf, changes = diagnostics(out_of_fold)

    results = args.out / "results" / "part2"
    results.mkdir(parents=True, exist_ok=True)
    tables = {
        "development_input_audit.csv": frame[["AQHI", *HISTORY, *CALENDAR]]
        .isna().sum().rename("Missing_Grid_Rows").rename_axis("Column").reset_index(),
        "forward_fold_metrics.csv": folds,
        "model_cv_summary.csv": summary,
        "model_cv_predictions.csv": format_predictions(out_of_fold),
        "residual_autocorrelations.csv": acf,
        "residuals_by_observed_change.csv": changes,
    }
    for name, table in tables.items():
        table.to_csv(results / name, index=False)
    save_coefficients(fit_models(frame), results / "full_development_ols_coefficients.csv")
    save_figures(out_of_fold, folds, acf, changes, args.out / "figures" / "part2")
    print(f"Development grid: {len(frame):,}; complete common rows: {len(common_rows(frame)):,}")
    print(summary.to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
