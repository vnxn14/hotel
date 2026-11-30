
# ==========================================
# STEP 17A.7: LOGISTIC REGRESSION GRID SEARCH V2
# ==========================================

import json
import time
import joblib
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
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
# STEP 17A.7.1: LOAD DATA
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

print("\nSTEP 17A.7.1: Load Data")
print("Training Features:", X_train.shape)
print("Validation Features:", X_val.shape)


# ==========================================
# STEP 17A.7.2: CREATE LR PIPELINE
# ==========================================

# Keep preprocessing consistent with previous tuning
categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

print("\nSTEP 17A.7.2: LR Pipeline Created!")


# ==========================================
# STEP 17A.7.3: FOCUSED GRID SEARCH
# ==========================================

param_grid = {
    "classifier__C": [1, 3, 10, 30, 100],
    "classifier__class_weight": [
        None,
        {0: 1, 1: 1.4},
        {0: 1, 1: 1.6},
        {0: 1, 1: 1.8},
        "balanced"
    ]
}

# Group identical feature combinations together
train_groups = pd.util.hash_pandas_object(
    X_train,
    index=False
)

group_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=group_cv,
    n_jobs=-1,
    verbose=1,
    refit=True,
    error_score="raise"
)

print("\nSTEP 17A.7.3: LR Focused Grid Search")
print("Total Combinations:", 25)
print("Cross-Validation: 3 Folds")

start_time = time.perf_counter()

grid_search.fit(
    X_train,
    y_train,
    groups=train_groups
)

tuning_time = time.perf_counter() - start_time

best_lr_model = grid_search.best_estimator_

best_cv_f1 = float(grid_search.best_score_)
best_cv_std = float(
    grid_search.cv_results_["std_test_score"][
        grid_search.best_index_
    ]
)

print("\nGrid Search Completed!")

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

print(f"\nBest Mean CV F1-score: {best_cv_f1:.4f}")
print(f"CV Standard Deviation: {best_cv_std:.4f}")
print(f"Tuning Time: {tuning_time:.3f} seconds")


# ==========================================
# STEP 17A.7.4: VALIDATION EVALUATION
# ==========================================

print("\nSTEP 17A.7.4: Grid V2 Validation Evaluation")

start_time = time.perf_counter()

y_val_proba = best_lr_model.predict_proba(X_val)[:, 1]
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
    "PR-AUC": average_precision_score(y_val, y_val_proba)
}

for metric, value in grid_results.items():
    print(f"{metric}: {value:.4f}")

print(f"\nInference Time: {inference_time:.3f} seconds")


# ==========================================
# STEP 17A.7.5: SAVE GRID SEARCH V2
# ==========================================

model_path = models_folder / "lr_tuned_v2.joblib"

joblib.dump(
    best_lr_model,
    model_path
)

cv_results_df = pd.DataFrame(grid_search.cv_results_)

cv_results_path = results_folder / "lr_cv_results_v2.csv"

cv_results_df.to_csv(
    cv_results_path,
    index=False
)

summary = {
    "model": "Logistic Regression",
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

summary_path = results_folder / "lr_tuning_summary_v2.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nSTEP 17A.7.5: Files Saved Successfully!")
print("Model:", model_path.name)
print("CV Results:", cv_results_path.name)
print("Summary:", summary_path.name)


# ==========================================
# STEP 17A.7.6: COMPARE DEFAULT, V1 AND V2
# ==========================================

print("\nSTEP 17A.7.6: LR Model Comparison")

# Load previous tuned V1 results
with open(
    results_folder / "lr_tuning_summary_v1.json",
    "r",
    encoding="utf-8"
) as file:
    v1_summary = json.load(file)


v1_results = v1_summary["validation_metrics"]
v1_cv_f1 = float(v1_summary["best_cv_f1"])


# Load true default baseline results
default_df = pd.read_csv(
    results_folder / "default_baseline_results.csv"
)

default_lr = default_df.loc[
    default_df["Model"] == "Logistic Regression"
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
        "PR-AUC (AP)" if metric == "PR-AUC" else metric
    )

    default_value = float(default_lr[default_column])
    v1_value = float(v1_results[metric])
    v2_value = float(grid_results[metric])

    comparison_rows.append({
        "Metric": metric,
        "Default": default_value,
        "Tuned V1": v1_value,
        "Grid V2": v2_value,
        "V2 - V1": v2_value - v1_value
    })

comparison_df = pd.DataFrame(comparison_rows)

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
    results_folder / "lr_v1_vs_v2_comparison.csv",
    index=False
)

print("\nV2 Comparison Saved Successfully!")
print("\nExisting V1 Model and Results Were Not Overwritten.")
