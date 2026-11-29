
# ==========================================
# STEP 17C.4: EVALUATE TUNED CATBOOST
# ==========================================

import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Project paths
project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "processed_data"
model_folder = project_root / "cancellation_prediction" / "saved_models"

# Load validation data
val_df = pd.read_csv(data_folder / "cp_validation.csv")

y_val = val_df["is_canceled"]

# Load saved CatBoost model and preprocessing information
model_package = joblib.load(
    model_folder / "catboost_tuned_v1.joblib"
)

tuned_model = model_package["model"]
X_val = val_df[model_package["feature_columns"]].copy()

# Prepare numerical features
for col, median in model_package["numeric_medians"].items():
    X_val[col] = X_val[col].fillna(median)

# Prepare categorical features
for col in model_package["categorical_features"]:
    X_val[col] = X_val[col].fillna("Unknown").astype(str)

# Predict cancellation probabilities
y_proba = tuned_model.predict_proba(X_val)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

# Evaluate model performance
results = {
    "Accuracy": accuracy_score(y_val, y_pred),
    "Precision": precision_score(y_val, y_pred),
    "Recall": recall_score(y_val, y_pred),
    "F1-score": f1_score(y_val, y_pred),
    "ROC-AUC": roc_auc_score(y_val, y_proba),
    "PR-AUC": average_precision_score(y_val, y_proba)
}

print("\nSTEP 17C.4: Tuned CatBoost Evaluation")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")







# ==========================================
# STEP 17C.5: SAVE TUNED CATBOOST RESULTS
# ==========================================

import json

results_folder = project_root / "cancellation_prediction" / "results"
results_folder.mkdir(parents=True, exist_ok=True)

summary_path = results_folder / "catboost_tuning_summary_v1.json"

with open(summary_path, "r", encoding="utf-8") as file:
    summary = json.load(file)

# Update tuned validation metrics
summary["validation_metrics"] = {
    metric: float(value)
    for metric, value in results.items()
}

# Remove obsolete initial baseline results
summary.pop("baseline_validation_metrics", None)

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nTuned CatBoost Validation Results Saved!")
