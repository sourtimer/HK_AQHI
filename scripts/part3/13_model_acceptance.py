
from pathlib import Path
import sys
import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

# Project paths

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "part3"
MODELS = ROOT / "models" / "part3"

DATA_FILE = RESULTS / "development_model_ready.csv"
MANIFEST_FILE = MODELS / "model_manifest.csv"
ABLATION_FILE = RESULTS / "feature_ablation_results.csv"

# Expected model configurations

HISTORY = [
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

FEATURE_GROUPS = {
    "F0_History": HISTORY,
    "F1_History_Hour": HISTORY + ["Hour"],
    "F4_History_All": HISTORY + [
        "Hour",
        "Weekday",
        "Month_sin",
        "Month_cos"
    ]
}

EXPECTED_MODELS = [
    ("Ridge", "F0_History"),
    ("Ridge", "F1_History_Hour"),
    ("Ridge", "F4_History_All"),
    ("Lasso", "F0_History"),
    ("Lasso", "F1_History_Hour"),
    ("Lasso", "F4_History_All")
]

# Load development data only

df = pd.read_csv(DATA_FILE)
df = df.sort_values("Time_Index").reset_index(drop=True)

# Reproduce calendar features
df["Month_sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["Month_cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

assert len(df) == 8486, "Unexpected development sample count"

assert (
    df["Date"].min() >= "2025-07-01"
    and df["Date"].max() <= "2026-06-30"
), "Development data contains unexpected dates"

manifest = pd.read_csv(MANIFEST_FILE)
ablation = pd.read_csv(ABLATION_FILE)

print("=" * 65)
print("AQHI MODEL ACCEPTANCE CHECK")
print("=" * 65)

print("Development samples:", len(df))
print("Independent test data loaded: NO")

# Check exported models

records = []

for model_name, group_name in EXPECTED_MODELS:

    filename = (
        f"{model_name.lower()}_{group_name.lower()}.joblib"
    )

    filepath = MODELS / filename
    features = FEATURE_GROUPS[group_name]

    print("\n" + "-" * 65)
    print(model_name, "|", group_name)
    print("-" * 65)

    errors = []

    try:
        # Check model file
        if not filepath.exists():
            raise FileNotFoundError(filepath)

        pipeline = joblib.load(filepath)

        # Check manifest
        manifest_match = manifest.loc[
            (manifest["Model"] == model_name)
            & (manifest["Feature_Group"] == group_name)
        ]

        if len(manifest_match) != 1:
            raise ValueError("Manifest entry missing or duplicated")

        saved_record = manifest_match.iloc[0]

        if saved_record["Model_File"] != filename:
            errors.append("Model filename mismatch")

        # Check the feature list in the manifest
        recorded_features = [
            value.strip()
            for value in str(saved_record["Features"]).split(",")
        ]

        if recorded_features != features:
            errors.append("Manifest feature list mismatch")

        # Check selected alpha
        cv_match = ablation.loc[
            (ablation["Model"] == model_name)
            & (ablation["Feature_Group"] == group_name)
        ]

        if len(cv_match) != 1:
            raise ValueError("Ablation entry missing or duplicated")

        expected_alpha = float(
            cv_match["Best_Alpha"].iloc[0]
        )

        fitted_alpha = float(
            pipeline.named_steps["model"].alpha
        )

        if not np.isclose(
            expected_alpha,
            fitted_alpha,
            rtol=1e-8,
            atol=1e-12
        ):
            errors.append("Alpha mismatch")

        if not np.isclose(
            float(saved_record["Alpha"]),
            fitted_alpha,
            rtol=1e-8,
            atol=1e-12
        ):
            errors.append("Manifest alpha mismatch")

        if int(saved_record["Training_Samples"]) != len(df):
            errors.append("Training sample count mismatch")

        # Check model input columns
        model_features = list(
            pipeline.feature_names_in_
        )

        if model_features != features:
            errors.append("Model input feature mismatch")

        # Prepare a small development sample
        X_sample = df[features].iloc[:100]

        if X_sample.isna().any().any():
            errors.append("Missing input values")

        # Check whether prediction works
        predictions = pipeline.predict(X_sample)

        if len(predictions) != len(X_sample):
            errors.append("Prediction length mismatch")

        if not np.isfinite(predictions).all():
            errors.append("Non-finite predictions")

        # Check repeatability of predictions
        predictions_again = pipeline.predict(X_sample)

        if not np.allclose(
            predictions,
            predictions_again,
            rtol=1e-10,
            atol=1e-10
        ):
            errors.append("Predictions are not repeatable")

        print("Model file:", filename)
        print("Alpha:", fitted_alpha)
        print("Input features:", len(features))
        print("Prediction samples:", len(predictions))
        print("Finite predictions:", np.isfinite(predictions).all())

        if errors:
            status = "FAIL"
            print("Status: FAIL")
            print("Problems:", errors)
        else:
            status = "PASS"
            print("Status: PASS")

    except Exception as exc:
        status = "FAIL"
        errors.append(str(exc))
        print("Status: FAIL")
        print("Problem:", exc)

    records.append({
        "Model": model_name,
        "Feature_Group": group_name,
        "Model_File": filename,
        "Status": status,
        "Problems": "; ".join(errors)
    })

# Save acceptance results

report = pd.DataFrame(records)

report_file = (
    RESULTS / "model_acceptance_report.csv"
)

report.to_csv(
    report_file,
    index=False
)

# Record Python environment

packages = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "joblib",
    "matplotlib"
]

environment = [
    f"Python: {platform.python_version()}",
    f"Platform: {platform.platform()}",
]

for package in packages:
    try:
        package_version = version(package)
    except Exception:
        package_version = "Not installed"

    environment.append(
        f"{package}: {package_version}"
    )

environment_file = (
    RESULTS / "model_environment.txt"
)

environment_file.write_text(
    "\n".join(environment),
    encoding="utf-8"
)

# Final summary

print("\n" + "=" * 65)
print("FINAL ACCEPTANCE SUMMARY")
print("=" * 65)

print(
    report[
        ["Model", "Feature_Group", "Status"]
    ].to_string(index=False)
)

passed = int((report["Status"] == "PASS").sum())

print(f"\nPassed: {passed}/{len(EXPECTED_MODELS)}")
print("Acceptance report:", report_file)
print("Environment file:", environment_file)
print("Independent test data used: NO")

if passed != len(EXPECTED_MODELS):
    print("\nAcceptance FAILED. Review problems above.")
    sys.exit(1)

print("\nAll exported models passed acceptance checks.")
