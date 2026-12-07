
import json
import pandas as pd
from pathlib import Path


results_folder = Path(__file__).resolve().parent / "results"
default_df = pd.read_csv(results_folder / "default_baseline_results.csv")


### ADDITIONAL MODELS - DEFAULT RESULTS ###
additional_results_folder = (Path(__file__).resolve().parents[1] / "additional_models" / "results")
additional_default_files = ["gnb_default_results.csv", "knn_default_results.csv"]
additional_default_rows = []
for filename in additional_default_files:
    file_path = additional_results_folder / filename
    extra_df = pd.read_csv(file_path)
    if len(extra_df) != 1:
        raise ValueError(f"Expected one result row in {filename}")
    additional_default_rows.append(extra_df)

default_df = pd.concat([default_df] + additional_default_rows,ignore_index=True)




metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC (AP)"]
model_names = ["Logistic Regression", "Random Forest", "CatBoost", "FNN", "Gaussian Naive Bayes", "K-Nearest Neighbors"]

assert default_df["Model"].is_unique
assert set(default_df["Model"]) == set(model_names)
print("\nDefault Baseline Results Loaded!")



### ------- LOAD TUNED MODEL RESULTS ------- ###

tuned_results = []
tuning_files = {
    "Logistic Regression": "lr_tuning_summary_v1.json",
    "Random Forest": "rf_tuning_summary_v2.json",
    "CatBoost": "catboost_tuning_summary_v2.json"
}

for model_name, filename in tuning_files.items():

    with open(results_folder / filename, "r", encoding="utf-8") as file:
        summary = json.load(file)

    validation = summary["validation_metrics"]
    row = {"Model": model_name, "Version": summary["version"]}

    for metric in metrics:
        source = "PR-AUC" if metric == "PR-AUC (AP)" else metric
        row[metric] = validation[source]

    tuned_results.append(row)

fnn_df = pd.read_csv(results_folder / "ann_validation_results_v2.csv")
assert len(fnn_df) == 1

fnn_validation = fnn_df.iloc[0]
fnn_row = {"Model": "FNN", "Version": "Tuned V2"}

for metric in metrics:
    source = "PR-AUC" if metric == "PR-AUC (AP)" else metric
    fnn_row[metric] = fnn_validation[source]

tuned_results.append(fnn_row)


### ADDITIONAL MODELS - TUNED V1 RESULTS ###
additional_tuned_files = {"Gaussian Naive Bayes": "gnb_tuned_v1_results.csv", "K-Nearest Neighbors": "knn_tuned_v1_results.csv"}
for model_name, filename in additional_tuned_files.items():
    file_path = additional_results_folder / filename
    extra_df = pd.read_csv(file_path)
    
    if len(extra_df) != 1:
        raise ValueError(f"Expected one result row in {filename}")
    
    extra_row = extra_df.iloc[0]
    
    if extra_row["Model"] != model_name:
        raise ValueError(f"Unexpected model name in {filename}")
    
    if extra_row["Version"] != "Tuned V1":
        raise ValueError(f"Unexpected model version in {filename}")
    
    missing_metrics = [
        metric for metric in metrics
        if metric not in extra_df.columns
    ]
    
    if missing_metrics:
        raise ValueError(f"Missing metrics in {filename}: {missing_metrics}")
    
    tuned_row = {"Model": model_name, "Version": extra_row["Version"]}
    
    for metric in metrics:
        tuned_row[metric] = float(extra_row[metric])
        
    tuned_results.append(tuned_row)
    
    



# Assemble the tuned model comparison
overall_df = pd.DataFrame(tuned_results)
overall_df = (overall_df.set_index("Model").loc[model_names].reset_index())

assert not overall_df[metrics].isna().any().any()
assert ((overall_df[metrics] >= 0) & (overall_df[metrics] <= 1)).all().all()

# Equal-weight Overall Performance Score (0–100)
default_df["Overall Score"] = default_df[metrics].mean(axis=1) * 100
overall_df["Overall Score"] = overall_df[metrics].mean(axis=1) * 100




### ------- DEFAULT VS TUNED COMPARISON ------- ###

default_lookup = default_df.set_index("Model")
tuned_lookup = overall_df.set_index("Model")

# Calculate baseline-to-tuned metric differences
comparison_results = []

for model_name in model_names:
    
    for metric in metrics + ["Overall Score"]:
        
        default_value = float(default_lookup.loc[model_name, metric])
        tuned_value = float(tuned_lookup.loc[model_name, metric])
        comparison_results.append({
            "Model": model_name,
            "Metric": metric,
            "Default": default_value,
            "Tuned / Selected": tuned_value,
            "Difference": tuned_value - default_value
        })

comparison_df = pd.DataFrame(comparison_results)
print("\nDefault vs Tuned Comparison:" + comparison_df.round(4).to_string(index=False))



### ------- SAVE COMPARISON RESULTS ------- ###

comparison_df.to_csv(results_folder / "default_vs_tuned_comparison.csv", index=False)
overall_df.to_csv(results_folder / "overall_model_comparison.csv", index=False)

print("\nOverall Tuned / Selected Model Performance:")
print(overall_df.round(4).to_string(index=False))
print("\nModel Comparison Results Saved Successfully!")