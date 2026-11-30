
import pandas as pd
import time
from pathlib import Path

# ==========================================
# STEP 15A: LOAD TRAINING DATASETS
# ==========================================

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "processed_data"

train_df = pd.read_csv(data_folder / "cp_train.csv")
val_df = pd.read_csv(data_folder / "cp_validation.csv")

# Separate features and target
X_train = train_df.drop(columns=["is_canceled"])
y_train = train_df["is_canceled"]

X_val = val_df.drop(columns=["is_canceled"])
y_val = val_df["is_canceled"]

print("Training Features:", X_train.shape)
print("Training Target:", y_train.shape)

print("\nValidation Features:", X_val.shape)
print("Validation Target:", y_val.shape)

print("\nTraining Cancellation Rate:", round(y_train.mean() * 100, 2), "%")
print("Validation Cancellation Rate:", round(y_val.mean() * 100, 2), "%")





# ==========================================
# STEP 15B: LOGISTIC REGRESSION BASELINE
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

# Identify feature types
categorical_features = X_train.select_dtypes(
    include=["object","str", "category"]
).columns.tolist()

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Numerical: Imputation + Scaling
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical: Imputation + One-Hot Encoding
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Full training pipeline
lr_pipeline = Pipeline([("preprocessing", preprocessor), ("model", LogisticRegression(max_iter=1000))])

# Training Time
start = time.perf_counter()
lr_pipeline.fit(X_train, y_train)
lr_training_time = time.perf_counter() - start

# Execution Time
start = time.perf_counter()
y_prob = lr_pipeline.predict_proba(X_val)[:, 1]
lr_inference_time = time.perf_counter() - start

y_pred = (y_prob >= 0.5).astype(int)

# Evaluation
print("\nLogistic Regression Baseline Results:")
print("Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Precision:", round(precision_score(y_val, y_pred), 4))
print("Recall:", round(recall_score(y_val, y_pred), 4))
print("F1-score:", round(f1_score(y_val, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, y_prob), 4))
print("PR-AUC:", round(average_precision_score(y_val, y_prob), 4))
print("Training Time:", round(lr_training_time, 3), "seconds")
print("Inference Time:", round(lr_inference_time, 3), "seconds")





# ==========================================
# STEP 15C: RANDOM FOREST BASELINE
# ==========================================

from sklearn.ensemble import RandomForestClassifier

# Random Forest Preprocessing
# One-Hot Encoding without StandardScaler

rf_preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Random Forest Pipeline
rf_pipeline = Pipeline([
    ("preprocessing", rf_preprocessor),
    ("model", RandomForestClassifier(random_state=42,n_jobs=-1))
])

# Training Time
start = time.perf_counter()
rf_pipeline.fit(X_train, y_train)
rf_training_time = time.perf_counter() - start

# Execution Time
start = time.perf_counter()
rf_prob = rf_pipeline.predict_proba(X_val)[:, 1]
rf_inference_time = time.perf_counter() - start

rf_pred = (rf_prob >= 0.5).astype(int)

# Evaluation
print("\nRandom Forest Baseline Results:")
print("Accuracy:", round(accuracy_score(y_val, rf_pred), 4))
print("Precision:", round(precision_score(y_val, rf_pred), 4))
print("Recall:", round(recall_score(y_val, rf_pred), 4))
print("F1-score:", round(f1_score(y_val, rf_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, rf_prob), 4))
print("PR-AUC:", round(average_precision_score(y_val, rf_prob), 4))
print("Training Time:", round(rf_training_time, 3), "seconds")
print("Inference Time:", round(rf_inference_time, 3), "seconds")





# ==========================================
# STEP 15D: CATBOOST BASELINE
# ==========================================

from catboost import CatBoostClassifier

# Prepare CatBoost datasets
X_train_cb = X_train.copy()
X_val_cb = X_val.copy()

# Handle categorical features
for col in categorical_features:
    X_train_cb[col] = X_train_cb[col].fillna("Unknown").astype(str)
    X_val_cb[col] = X_val_cb[col].fillna("Unknown").astype(str)

# Handle numerical missing values using training medians
train_medians = X_train[numerical_features].median()

X_train_cb[numerical_features] = (
    X_train_cb[numerical_features].fillna(train_medians)
)

X_val_cb[numerical_features] = (
    X_val_cb[numerical_features].fillna(train_medians)
)

# Initialize CatBoost
cb_model = CatBoostClassifier(random_seed=42,verbose=False)

# Training Time
start = time.perf_counter()
cb_model.fit(
    X_train_cb,
    y_train,
    cat_features=categorical_features
)
cb_training_time = time.perf_counter() - start

# Inference Time
start = time.perf_counter()
cb_prob = cb_model.predict_proba(X_val_cb)[:, 1]
cb_inference_time = time.perf_counter() - start

cb_pred = (cb_prob >= 0.5).astype(int)

# Evaluation
print("\nCatBoost Baseline Results:")
print("Accuracy:", round(accuracy_score(y_val, cb_pred), 4))
print("Precision:", round(precision_score(y_val, cb_pred), 4))
print("Recall:", round(recall_score(y_val, cb_pred), 4))
print("F1-score:", round(f1_score(y_val, cb_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, cb_prob), 4))
print("PR-AUC:", round(average_precision_score(y_val, cb_prob), 4))
print("Training Time:", round(cb_training_time, 3), "seconds")
print("Inference Time:", round(cb_inference_time, 3), "seconds")





# ==========================================
# STEP 15E: FNN (MLP) DEFAULT BASELINE
# ==========================================

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# 1. INTERNAL TRAINING / VALIDATION SPLIT
# ==========================================

# Group identical feature combinations
train_groups = pd.util.hash_pandas_object(
    X_train, index=False
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

inner_train_idx, inner_val_idx = next(
    splitter.split(X_train, y_train, groups=train_groups)
)

X_inner_train = X_train.iloc[inner_train_idx]
X_inner_val = X_train.iloc[inner_val_idx]

y_inner_train = y_train.iloc[inner_train_idx]
y_inner_val = y_train.iloc[inner_val_idx]

# ==========================================
# 2. PREPROCESS INTERNAL DATA
# ==========================================

# Reuse LR preprocessing rules
ann_preprocessor = clone(
    lr_pipeline.named_steps["preprocessing"]
)

inner_preprocessor = clone(ann_preprocessor)

X_inner_train_ann = inner_preprocessor.fit_transform(
    X_inner_train
)

X_inner_val_ann = inner_preprocessor.transform(
    X_inner_val
)

# Convert sparse matrices to dense arrays
if hasattr(X_inner_train_ann, "toarray"):
    X_inner_train_ann = X_inner_train_ann.toarray()

if hasattr(X_inner_val_ann, "toarray"):
    X_inner_val_ann = X_inner_val_ann.toarray()

X_inner_train_ann = X_inner_train_ann.astype(np.float32)
X_inner_val_ann = X_inner_val_ann.astype(np.float32)

# ==========================================
# 3. BUILD BASELINE FNN
# ==========================================

def build_baseline_fnn(input_dim):

    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ==========================================
# 4. SELECT EPOCHS USING INTERNAL VALIDATION
# ==========================================

keras.backend.clear_session()
keras.utils.set_random_seed(42)

inner_model = build_baseline_fnn(
    X_inner_train_ann.shape[1]
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = inner_model.fit(
    X_inner_train_ann,
    y_inner_train.to_numpy(dtype="float32"),
    validation_data=(
        X_inner_val_ann,
        y_inner_val.to_numpy(dtype="float32")
    ),
    epochs=35,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=0
)

best_epoch = int(
    np.argmin(history.history["val_loss"]) + 1
)

print("\nFNN Baseline Best Epoch:", best_epoch)

# ==========================================
# 5. PREPROCESS FULL TRAINING DATA
# ==========================================

ann_preprocessor = clone(
    lr_pipeline.named_steps["preprocessing"]
)

X_train_ann = ann_preprocessor.fit_transform(X_train)
X_val_ann = ann_preprocessor.transform(X_val)

if hasattr(X_train_ann, "toarray"):
    X_train_ann = X_train_ann.toarray()

if hasattr(X_val_ann, "toarray"):
    X_val_ann = X_val_ann.toarray()

X_train_ann = X_train_ann.astype(np.float32)
X_val_ann = X_val_ann.astype(np.float32)

print("\nFNN Training Shape:", X_train_ann.shape)
print("FNN Validation Shape:", X_val_ann.shape)

# ==========================================
# 6. TRAIN BASELINE FNN ON FULL TRAINING DATA
# ==========================================

keras.backend.clear_session()
keras.utils.set_random_seed(42)

ann_model = build_baseline_fnn(
    X_train_ann.shape[1]
)

start = time.perf_counter()

ann_model.fit(
    X_train_ann,
    y_train.to_numpy(dtype="float32"),
    epochs=best_epoch,
    batch_size=32,
    verbose=1
)

ann_training_time = time.perf_counter() - start

# ==========================================
# 7. EVALUATE ON EXTERNAL VALIDATION
# ==========================================

start = time.perf_counter()

ann_prob = ann_model.predict(
    X_val_ann, verbose=0
).ravel()

ann_inference_time = time.perf_counter() - start

ann_pred = (ann_prob >= 0.5).astype(int)

print("\nFNN Default Baseline Results:")

print("Accuracy:",
      round(accuracy_score(y_val, ann_pred), 4))

print("Precision:",
      round(precision_score(y_val, ann_pred, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_val, ann_pred), 4))

print("F1-score:",
      round(f1_score(y_val, ann_pred), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_val, ann_prob), 4))

print("PR-AUC (AP):",
      round(average_precision_score(y_val, ann_prob), 4))

print("\nSelected Epochs:", best_epoch)

print("Training Time:",
      round(ann_training_time, 3), "seconds")

print("Inference Time:",
      round(ann_inference_time, 3), "seconds")





# ==========================================
# STEP 15F: SAVE DEFAULT BASELINE RESULTS
# ==========================================

# Create results folder
results_folder = Path(__file__).resolve().parent / "results"
results_folder.mkdir(parents=True, exist_ok=True)

# Collect predictions from all four models
model_predictions = {
    "Logistic Regression": (y_pred, y_prob),
    "Random Forest": (rf_pred, rf_prob),
    "CatBoost": (cb_pred, cb_prob),
    "FNN": (ann_pred, ann_prob)
}

# Calculate evaluation metrics
results = []

for model_name, (predictions, probabilities) in model_predictions.items():

    results.append({
        "Model": model_name,
        "Version": "Default",
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions),
        "F1-score": f1_score(y_val, predictions),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "PR-AUC (AP)": average_precision_score(y_val, probabilities)
    })

# Save to CSV
results_df = pd.DataFrame(results)

results_df.to_csv(
    results_folder / "default_baseline_results.csv",
    index=False
)

print("\nDefault Baseline Results:")
print(results_df.round(4).to_string(index=False))

print("\nDefault Baseline Results Saved Successfully!")
