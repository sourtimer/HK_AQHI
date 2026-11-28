
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results" / "part3"

coef_df = pd.read_csv(
    RESULT_DIR / "lasso_coefficients.csv"
)
summary_df = pd.read_csv(
    RESULT_DIR / "lasso_summary.csv"
)
cv_df = pd.read_csv(
    RESULT_DIR / "lasso_cv_results.csv"
)

# Focus on Group B
group_name = "B_History_Calendar"

group_coef = coef_df[
    coef_df["Feature_Group"] == group_name
].copy()

group_coef["Abs_Coefficient"] = (
    group_coef["Coefficient"].abs()
)

group_coef["Selected"] = (
    group_coef["Abs_Coefficient"] > 1e-6
)

# Identify original feature categories
def identify_category(name):
    if "Lag_" in name or "Rolling_Mean_24" in name:
        return "Historical AQHI"
    if "Month_" in name:
        return "Month (cyclical)"
    if "Hour_" in name:
        return "Hour"
    if "Weekday_" in name:
        return "Weekday"
    return "Other"


group_coef["Category"] = (
    group_coef["Feature"].apply(identify_category)
)

selected = group_coef[
    group_coef["Selected"]
].sort_values(
    "Abs_Coefficient", ascending=False
)

print("=" * 65)
print("LASSO FEATURE SELECTION ANALYSIS")
print("=" * 65)

print("\n[SELECTED FEATURES]")
print(
    selected[
        ["Feature", "Coefficient", "Category"]
    ].to_string(index=False)
)

print("\n[FEATURE SELECTION BY CATEGORY]")

category_summary = group_coef.groupby(
    "Category"
).agg(
    Total=("Feature", "count"),
    Selected=("Selected", "sum")
).reset_index()

category_summary["Removed"] = (
    category_summary["Total"]
    - category_summary["Selected"]
)

print(category_summary.to_string(index=False))

print("\n[OVERALL]")
print("Total features:", len(group_coef))
print("Selected:", len(selected))
print("Removed:", len(group_coef) - len(selected))

# Compare CV scores by fold
print("\n[CV MAE BY FOLD]")

for group in ["A_History", "B_History_Calendar"]:
    best_alpha = summary_df.loc[
        summary_df["Feature_Group"] == group,
        "Best_Alpha"
    ].iloc[0]

    matched = cv_df[
        (cv_df["Feature_Group"] == group)
        & np.isclose(
            cv_df["Alpha"],
            best_alpha,
            rtol=1e-8,
            atol=1e-12
        )
    ]

    if len(matched) != 1:
        raise ValueError(
            f"Cannot identify best alpha for {group}"
        )

    row = matched.iloc[0]

    print(f"\n{group} (alpha={best_alpha:.6g})")

    for fold in range(1, 5):
        print(
            f"Fold {fold}: "
            f"MAE = {row[f'Fold_{fold}_MAE']:.6f}"
        )

# Save results
selected.to_csv(
    RESULT_DIR / "lasso_selected_features.csv",
    index=False
)

category_summary.to_csv(
    RESULT_DIR / "lasso_selection_by_category.csv",
    index=False
)

print("\nSaved feature selection results.")
print("Step 5 completed.")
