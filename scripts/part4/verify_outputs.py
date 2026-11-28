"""Independent consistency checks for the completed Part4 development outputs."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
results = ROOT / "results" / "part4"
pred = pd.read_csv(results / "model_cv_predictions.csv", parse_dates=["Date"])
folds = pd.read_csv(results / "forward_fold_metrics.csv")
summary = pd.read_csv(results / "model_cv_summary.csv")

assert len(pred) == 5 * 4 * 720
assert not pred.duplicated(["Model", "Fold", "Time_Index"]).any()
assert pred.groupby("Model").size().eq(2880).all()
assert np.isfinite(pred[["Actual", "Predicted", "Absolute_Error"]]).all().all()
assert np.allclose(pred["Absolute_Error"], (pred["Actual"] - pred["Predicted"]).abs())
keys = ["Fold", "Time_Index"]
assert pred.groupby("Model")["Actual"].apply(lambda x: len(x)).eq(2880).all()
wide = pred.pivot(index=keys, columns="Model", values="Actual")
assert wide.notna().all().all()
assert pred.groupby(keys)["Actual"].nunique().eq(1).all()

recomputed = []
for (model, fold), group in pred.groupby(["Model", "Fold"]):
    error = group["Actual"] - group["Predicted"]
    recomputed.append({"Model": model, "Fold": fold, "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean())})
recomputed = pd.DataFrame(recomputed)
check = folds.merge(recomputed, on=["Model", "Fold"], suffixes=("_saved", "_new"))
assert np.allclose(check["MAE_saved"], check["MAE_new"])
assert np.allclose(check["RMSE_saved"], check["RMSE_new"])
mean_check = folds.groupby("Model")[["MAE", "RMSE"]].mean()
for _, row in summary.iterrows():
    assert np.allclose([row["CV_MAE"], row["CV_RMSE"]], mean_check.loc[row["Model"]])

baseline = pd.read_csv(ROOT / "results" / "part2" / "model_cv_predictions.csv")
merged = pred.merge(baseline, on=["Model", "Fold", "Time_Index"], suffixes=("_D", "_B"))
assert len(merged) == 3 * 2880
assert np.allclose(merged["Actual_D"], merged["Actual_B"])
assert np.allclose(merged["Predicted_D"], merged["Predicted_B"], atol=1e-10)

manifest = pd.read_csv(ROOT / "models" / "part4" / "model_manifest.csv")
dev = pd.read_csv(ROOT / "data" / "processed" / "aqhi_development.csv")
required = ["AQHI", "Lag_1", "Lag_24", "Lag_168", "Rolling_Mean_24", "Hour", "Weekday", "Month"]
dev = dev.dropna(subset=required).copy()
dev["Hour_Position"] = dev["Hour"] - 1
dev["Month_sin"] = np.sin(2 * np.pi * dev["Month"] / 12)
dev["Month_cos"] = np.cos(2 * np.pi * dev["Month"] / 12)
for _, row in manifest.iterrows():
    model = joblib.load(ROOT / "models" / "part4" / row["Model_File"])
    values = model.predict(dev.iloc[:50])
    assert values.shape == (50,) and np.isfinite(values).all()
    hour_model = model.named_steps["features"].named_transformers_["hour"]
    endpoints = pd.DataFrame({"Hour_Position": [0, 24]})
    assert np.allclose(hour_model.transform(endpoints), hour_model.transform(endpoints.iloc[::-1]))

for name in ["01_cv_model_comparison.png", "02_spline_complexity_selection.png", "03_nonlinear_hour_patterns.png", "04_error_by_hour.png", "05_one_week_forecasts.png"]:
    path = ROOT / "figures" / "part4" / name
    assert path.exists() and path.stat().st_size > 20_000
print("PASS: 14,400 aligned predictions; fold metrics and summaries reproduced.")
print("PASS: all 8,640 baseline predictions match Part2 within 1e-10.")
print("PASS: both saved spline models reload and predict; cyclic endpoints agree.")
print("PASS: all five figures are present.")
