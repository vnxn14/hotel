
import json
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 18.1: LOAD DEFAULT BASELINE RESULTS
# ==========================================

results_folder = Path(__file__).resolve().parent / "results"

default_df = pd.read_csv(
    results_folder / "default_baseline_results.csv"
)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC (AP)"
]

model_names = [
    "Logistic Regression",
    "Random Forest",
    "CatBoost",
    "FNN"
]

# Check default baseline data
assert default_df["Model"].is_unique
assert set(default_df["Model"]) == set(model_names)

print("\nDefault Baseline Results Loaded!")


# ==========================================
# STEP 18.2: LOAD TUNED MODEL RESULTS
# ==========================================

tuned_results = []

# Tuning summary files
tuning_files = {
    "Logistic Regression": "lr_tuning_summary_v1.json",
    "Random Forest": "rf_tuning_summary_v2.json",
    "CatBoost": "catboost_tuning_summary_v2.json"
}

# Load LR, RF and CatBoost
for model_name, filename in tuning_files.items():

    with open(
        results_folder / filename,
        "r",
        encoding="utf-8"
    ) as file:
        summary = json.load(file)

    validation = summary["validation_metrics"]

    row = {
        "Model": model_name,
        "Version": summary["version"]
    }

    for metric in metrics:
        source = "PR-AUC" if metric == "PR-AUC (AP)" else metric
        row[metric] = validation[source]

    tuned_results.append(row)

# Load selected FNN
fnn_df = pd.read_csv(
    results_folder / "ann_validation_results_v2.csv"
)

assert len(fnn_df) == 1

fnn_validation = fnn_df.iloc[0]

fnn_row = {
    "Model": "FNN",
    "Version": "Tuned V2"
}

for metric in metrics:
    source = "PR-AUC" if metric == "PR-AUC (AP)" else metric
    fnn_row[metric] = fnn_validation[source]

tuned_results.append(fnn_row)

# Create overall model comparison
overall_df = pd.DataFrame(tuned_results)

overall_df = (
    overall_df.set_index("Model")
    .loc[model_names]
    .reset_index()
)

# Check metrics
assert not overall_df[metrics].isna().any().any()
assert ((overall_df[metrics] >= 0) & (overall_df[metrics] <= 1)).all().all()

# Equal-weight Overall Performance Score (0–100)
default_df["Overall Score"] = default_df[metrics].mean(axis=1) * 100
overall_df["Overall Score"] = overall_df[metrics].mean(axis=1) * 100

print("\nTuned / Selected Model Results Loaded!")


# ==========================================
# STEP 18.3: DEFAULT VS TUNED COMPARISON
# ==========================================

default_lookup = default_df.set_index("Model")
tuned_lookup = overall_df.set_index("Model")

comparison_results = []

for model_name in model_names:

    for metric in metrics + ["Overall Score"]:

        default_value = float(
            default_lookup.loc[model_name, metric]
        )

        tuned_value = float(
            tuned_lookup.loc[model_name, metric]
        )

        comparison_results.append({
            "Model": model_name,
            "Metric": metric,
            "Default": default_value,
            "Tuned / Selected": tuned_value,
            "Difference": tuned_value - default_value
        })

comparison_df = pd.DataFrame(comparison_results)

print("\nDefault vs Tuned Comparison:")
print(comparison_df.round(4).to_string(index=False))


# ==========================================
# STEP 18.4: SAVE COMPARISON RESULTS
# ==========================================

comparison_df.to_csv(
    results_folder / "default_vs_tuned_comparison.csv",
    index=False
)

overall_df.to_csv(
    results_folder / "overall_model_comparison.csv",
    index=False
)

print("\nOverall Tuned / Selected Model Performance:")
print(overall_df.round(4).to_string(index=False))

print("\nModel Comparison Results Saved Successfully!")
