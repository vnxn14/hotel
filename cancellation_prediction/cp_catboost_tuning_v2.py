
# ==========================================
# STEP 17C.5: CATBOOST FOCUSED GRID SEARCH V2
# ==========================================

import json
import time
import joblib
import pandas as pd

from pathlib import Path
from math import prod

from catboost import CatBoostClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==========================================
# STEP 17C.5.1: LOAD DATA
# ==========================================

project_root = Path(__file__).resolve().parent.parent

data_folder = project_root / "processed_data"
results_folder = project_root / "cancellation_prediction" / "results"
models_folder = project_root / "cancellation_prediction" / "saved_models"

results_folder.mkdir(parents=True, exist_ok=True)
models_folder.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(data_folder / "cp_train.csv")
val_df = pd.read_csv(data_folder / "cp_validation.csv")

X_train = train_df.drop(columns=["is_canceled"])
y_train = train_df["is_canceled"]

X_val = val_df.drop(columns=["is_canceled"])
y_val = val_df["is_canceled"]

assert X_train.columns.tolist() == X_val.columns.tolist(), (
    "Training and validation features do not match."
)

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]

print("\nSTEP 17C.5.1: Load Data")
print("Training Features:", X_train.shape)
print("Validation Features:", X_val.shape)
print("Numerical Features:", len(numerical_features))
print("Categorical Features:", len(categorical_features))
print("Feature Consistency Check: Passed!")


# ==========================================
# STEP 17C.5.2: PREPARE CATBOOST DATA
# ==========================================

# Keep preprocessing consistent with Tuned V1
X_train_cb = X_train.copy()
X_val_cb = X_val.copy()

# Check missing values before preprocessing
numeric_missing = int(
    X_train[numerical_features].isna().sum().sum()
)

print("\nNumerical Missing Values Before Filling:", numeric_missing)

# Training medians only
numeric_medians = X_train[numerical_features].median()

for col in numerical_features:
    X_train_cb[col] = X_train_cb[col].fillna(
        numeric_medians[col]
    )

    X_val_cb[col] = X_val_cb[col].fillna(
        numeric_medians[col]
    )

# Prepare categorical columns
for col in categorical_features:
    X_train_cb[col] = (
        X_train_cb[col].fillna("Unknown").astype(str)
    )

    X_val_cb[col] = (
        X_val_cb[col].fillna("Unknown").astype(str)
    )

assert not X_train_cb.isna().any().any()
assert not X_val_cb.isna().any().any()

print("\nSTEP 17C.5.2: CatBoost Data Preparation")
print("Training Shape:", X_train_cb.shape)
print("Validation Shape:", X_val_cb.shape)
print("Missing Values: 0")
print("Data Preparation Completed!")


# ==========================================
# STEP 17C.5.3: FOCUSED GRID SEARCH
# ==========================================

catboost_model = CatBoostClassifier(
    iterations=500,
    depth=6,
    learning_rate=0.03,
    loss_function="Logloss",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

# Focused around the best V1 configuration
param_grid = {
    "iterations": [500, 700],
    "depth": [7, 8],
    "learning_rate": [0.05],
    "l2_leaf_reg": [5, 7, 9]
}

# Load V1 results for comparison
with open(
    results_folder / "catboost_tuning_summary_v1.json",
    "r",
    encoding="utf-8"
) as file:
    v1_summary = json.load(file)

# Verify V1 best configuration is included
for parameter, value in v1_summary["best_parameters"].items():
    assert value in param_grid[parameter], (
        f"V1 best parameter is missing: {parameter}"
    )

# Group identical feature combinations
train_groups = pd.util.hash_pandas_object(
    X_train,
    index=False
)

group_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

n_candidates = prod(
    len(values) for values in param_grid.values()
)

grid_search = GridSearchCV(
    estimator=catboost_model,
    param_grid=param_grid,
    scoring="f1",
    cv=group_cv,
    n_jobs=1,
    verbose=1,
    refit=True,
    error_score="raise"
)

print("\nSTEP 17C.5.3: CatBoost Focused Grid Search")
print("Unique Training Groups:", train_groups.nunique())
print("Total Combinations:", n_candidates)
print("Cross-Validation: 3 Folds")

start_time = time.perf_counter()

grid_search.fit(
    X_train_cb,
    y_train,
    groups=train_groups,
    cat_features=categorical_features
)

tuning_time = time.perf_counter() - start_time

best_catboost_model = grid_search.best_estimator_

best_cv_f1 = float(grid_search.best_score_)

best_cv_std = float(
    grid_search.cv_results_["std_test_score"][
        grid_search.best_index_
    ]
)

print("\nCatBoost Grid Search Completed!")

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

print(f"\nBest Mean CV F1-score: {best_cv_f1:.4f}")
print(f"CV Standard Deviation: {best_cv_std:.4f}")
print(f"Tuning Time: {tuning_time:.3f} seconds")


# ==========================================
# STEP 17C.5.4: VALIDATION EVALUATION
# ==========================================

print("\nSTEP 17C.5.4: Grid V2 Validation Evaluation")

start_time = time.perf_counter()

y_val_proba = best_catboost_model.predict_proba(
    X_val_cb
)[:, 1]

# Same threshold as previous models
y_val_pred = (y_val_proba >= 0.5).astype(int)

inference_time = time.perf_counter() - start_time

grid_results = {
    "Accuracy": accuracy_score(y_val, y_val_pred),
    "Precision": precision_score(
        y_val, y_val_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_val, y_val_pred, zero_division=0
    ),
    "F1-score": f1_score(
        y_val, y_val_pred, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_val, y_val_proba),
    "PR-AUC": average_precision_score(
        y_val, y_val_proba
    )
}

print("\nCatBoost Grid V2 Results:")

for metric, value in grid_results.items():
    print(f"{metric}: {value:.4f}")

print(f"\nInference Time: {inference_time:.3f} seconds")


# ==========================================
# STEP 17C.5.5: SAVE GRID SEARCH V2
# ==========================================

print("\nSTEP 17C.5.5: Save CatBoost Grid V2")

# Same package structure as V1
model_package = {
    "model": best_catboost_model,
    "numeric_medians": numeric_medians.to_dict(),
    "categorical_features": categorical_features,
    "feature_columns": X_train.columns.tolist()
}

model_path = models_folder / "catboost_tuned_v2.joblib"

joblib.dump(
    model_package,
    model_path
)

# Save all candidate results
cv_results_df = pd.DataFrame(
    grid_search.cv_results_
)

cv_results_path = (
    results_folder / "catboost_cv_results_v2.csv"
)

cv_results_df.to_csv(
    cv_results_path,
    index=False
)

# Save performance summary
summary = {
    "model": "CatBoost",
    "version": "Tuned V2",
    "search_method": "GridSearchCV",
    "cross_validation": "StratifiedGroupKFold",
    "cv_folds": 3,
    "n_candidates": len(cv_results_df),
    "best_parameters": grid_search.best_params_,
    "best_cv_f1": best_cv_f1,
    "best_cv_f1_std": best_cv_std,
    "validation_threshold": 0.5,
    "validation_metrics": {
        metric: float(value)
        for metric, value in grid_results.items()
    },
    "tuning_time_seconds": float(tuning_time),
    "inference_time_seconds": float(inference_time)
}

summary_path = (
    results_folder / "catboost_tuning_summary_v2.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nCatBoost V2 Files Saved Successfully!")
print("Model:", model_path.name)
print("CV Results:", cv_results_path.name)
print("Summary:", summary_path.name)


# ==========================================
# STEP 17C.5.6: COMPARE DEFAULT, V1 AND V2
# ==========================================

print("\nSTEP 17C.5.6: CatBoost Model Comparison")

v1_results = v1_summary["validation_metrics"]

v1_cv_f1 = float(
    v1_summary["best_cv_f1"]
)

# Load official default baseline results
default_df = pd.read_csv(
    results_folder / "default_baseline_results.csv"
)

default_cb = default_df.loc[
    default_df["Model"] == "CatBoost"
].iloc[0]

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC"
]

comparison_rows = []

for metric in metrics:

    default_column = (
        "PR-AUC (AP)"
        if metric == "PR-AUC"
        else metric
    )

    default_value = float(
        default_cb[default_column]
    )

    v1_value = float(
        v1_results[metric]
    )

    v2_value = float(
        grid_results[metric]
    )

    comparison_rows.append({
        "Metric": metric,
        "Default": default_value,
        "Tuned V1": v1_value,
        "Grid V2": v2_value,
        "V2 - V1": v2_value - v1_value
    })

comparison_df = pd.DataFrame(
    comparison_rows
)

print("\nValidation Performance Comparison:")

print(
    comparison_df.to_string(
        index=False,
        float_format="%.4f"
    )
)

print("\nCross-Validation F1 Comparison:")
print(f"Tuned V1 CV F1: {v1_cv_f1:.4f}")
print(f"Grid V2 CV F1: {best_cv_f1:.4f}")
print(f"CV Difference: {best_cv_f1 - v1_cv_f1:+.4f}")

comparison_df.to_csv(
    results_folder / "catboost_v1_vs_v2_comparison.csv",
    index=False
)

print("\nV2 Comparison Saved Successfully!")
print("\nExisting V1 Model and Results Were Not Overwritten.")
