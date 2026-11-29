
# ==========================================
# STEP 17D.V2.1: LOAD DATA FOR FNN TUNING V2
# ==========================================

import gc
import json
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from itertools import product
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout


# Project settings
SEED = 42
THRESHOLD = 0.50
MAX_EPOCHS = 35
PATIENCE = 5

# Project directories
project_root = Path(__file__).resolve().parent.parent

data_folder = project_root / "processed_data"
results_folder = project_root / "cancellation_prediction" / "results"
models_folder = project_root / "cancellation_prediction" / "saved_models"

results_folder.mkdir(parents=True, exist_ok=True)
models_folder.mkdir(parents=True, exist_ok=True)

# Check required files
required_files = [
    data_folder / "cp_train.csv",
    data_folder / "cp_validation.csv",
    models_folder / "ann_selected_v1.keras",
    models_folder / "ann_preprocessor_v1.joblib",
    results_folder / "default_baseline_results.csv"
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

# Load training and validation data
train_df = pd.read_csv(data_folder / "cp_train.csv")
val_df = pd.read_csv(data_folder / "cp_validation.csv")

# Separate features and target
X_train = train_df.drop(columns=["is_canceled"])
y_train = train_df["is_canceled"]

X_val = val_df.drop(columns=["is_canceled"])
y_val = val_df["is_canceled"]

# Verify feature consistency
assert X_train.columns.tolist() == X_val.columns.tolist(), (
    "Training and validation features do not match."
)

# Identify numerical and categorical features
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]

print("\nSTEP 17D.V2.1: Load Data for FNN Tuning V2")

print("Training Features:", X_train.shape)
print("Training Target:", y_train.shape)

print("\nValidation Features:", X_val.shape)
print("Validation Target:", y_val.shape)

print("\nNumerical Features:", len(numerical_features))
print("Categorical Features:", len(categorical_features))
print("Total Features:", len(X_train.columns))

print("\nFeature Consistency Check: Passed!")




# ==========================================
# STEP 17D.V2.2: FNN DATA PREPROCESSING
# ==========================================

# Numerical features: imputation + scaling
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical features: imputation + one-hot encoding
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

# Combine numerical and categorical preprocessing
ann_preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("\nSTEP 17D.V2.2: FNN Data Preprocessing")
print("Numerical Pipeline: Median Imputation + StandardScaler")
print("Categorical Pipeline: Constant Imputation + OneHotEncoder")
print("\nFNN Preprocessing Pipeline Created Successfully!")




# ==========================================
# STEP 17D.V2.3: BUILD FNN MODEL AND DEFINE HYPERPARAMETERS
# ==========================================

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(SEED)


# Function to build FNN with different hyperparameters
def build_ann(input_dim, hidden_units, dropout_rate, learning_rate):

    model = Sequential()

    # Input layer
    model.add(Input(shape=(input_dim,)))

    # Hidden layers
    for units in hidden_units:

        model.add(Dense(
            units,
            activation="relu"
        ))

        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))

    # Output layer for binary classification
    model.add(Dense(
        1,
        activation="sigmoid"
    ))

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# DEFINE HYPERPARAMETER SEARCH SPACE
# ==========================================

hidden_units_options = [
    (64, 32),
    (128, 64),
    (128, 64, 32)
]

dropout_rate_options = [
    0.0,
    0.2
]

learning_rate_options = [
    0.001,
    0.0005
]

batch_size_options = [
    32,
    64
]


# Generate all hyperparameter combinations
ann_configs = []

for hidden_units, dropout_rate, learning_rate, batch_size in product(
    hidden_units_options,
    dropout_rate_options,
    learning_rate_options,
    batch_size_options
):

    ann_configs.append({
        "hidden_units": hidden_units,
        "dropout_rate": dropout_rate,
        "learning_rate": learning_rate,
        "batch_size": batch_size
    })


# Verify number of configurations
assert len(ann_configs) == 24, (
    "Unexpected number of FNN configurations."
)


# Test FNN architecture
sample_config = ann_configs[0]

sample_model = build_ann(
    input_dim=len(numerical_features) + len(categorical_features),
    hidden_units=sample_config["hidden_units"],
    dropout_rate=sample_config["dropout_rate"],
    learning_rate=sample_config["learning_rate"]
)

print("\nSTEP 17D.V2.3: FNN Model Configuration")

print("Hidden Layer Options:", hidden_units_options)
print("Dropout Rate Options:", dropout_rate_options)
print("Learning Rate Options:", learning_rate_options)
print("Batch Size Options:", batch_size_options)

print("\nTotal Hyperparameter Combinations:", len(ann_configs))

print("\nFNN Architecture Test:")
print("Hidden Units:", sample_config["hidden_units"])
print("Dropout Rate:", sample_config["dropout_rate"])
print("Learning Rate:", sample_config["learning_rate"])
print("Batch Size:", sample_config["batch_size"])

print("\nFNN Model Builder Created Successfully!")

# Clear the sample model before tuning
del sample_model
tf.keras.backend.clear_session()






# ==========================================
# STEP 17D.V2.4: FNN HYPERPARAMETER TUNING
# ==========================================

# Group identical feature combinations
train_groups = pd.util.hash_pandas_object(
    X_train,
    index=False
)

# Split training data for internal validation
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

inner_train_idx, inner_val_idx = next(
    splitter.split(
        X_train,
        y_train,
        groups=train_groups
    )
)

# Create internal training and validation datasets
X_inner_train = X_train.iloc[inner_train_idx]
X_inner_val = X_train.iloc[inner_val_idx]

y_inner_train = y_train.iloc[
    inner_train_idx
].to_numpy(dtype="float32")

y_inner_val = y_train.iloc[
    inner_val_idx
].to_numpy(dtype="float32")


# ==========================================
# PREPROCESS INTERNAL DATA
# ==========================================

# Fit preprocessing on internal training only
inner_preprocessor = clone(ann_preprocessor)

X_inner_train_ann = inner_preprocessor.fit_transform(
    X_inner_train
).astype("float32")

X_inner_val_ann = inner_preprocessor.transform(
    X_inner_val
).astype("float32")

# Check preprocessed values
assert np.isfinite(X_inner_train_ann).all(), (
    "Invalid values in internal training data."
)

assert np.isfinite(X_inner_val_ann).all(), (
    "Invalid values in internal validation data."
)

print("\nSTEP 17D.V2.4: FNN Hyperparameter Tuning")

print("Internal Training:", X_inner_train_ann.shape)
print("Internal Validation:", X_inner_val_ann.shape)
print("Unique Training Groups:", train_groups.nunique())
print("Total Candidates:", len(ann_configs))
print("Maximum Epochs:", MAX_EPOCHS)
print("Early Stopping Patience:", PATIENCE)


# ==========================================
# TRAIN ALL 24 FNN CANDIDATES
# ==========================================

trial_results = []
trial_histories = {}

search_start = time.perf_counter()

for config_id, config in enumerate(ann_configs, start=1):

    print(
        f"\nTraining FNN Candidate "
        f"{config_id}/{len(ann_configs)}"
    )

    print("Hyperparameters:", config, flush=True)

    # Clear previous model
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    # Build model for current configuration
    model = build_ann(
        input_dim=X_inner_train_ann.shape[1],
        hidden_units=config["hidden_units"],
        dropout_rate=config["dropout_rate"],
        learning_rate=config["learning_rate"]
    )

    # Stop when validation loss stops improving
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True
    )

    start_time = time.perf_counter()

    # Train current candidate
    history = model.fit(
        X_inner_train_ann,
        y_inner_train,
        validation_data=(
            X_inner_val_ann,
            y_inner_val
        ),
        epochs=MAX_EPOCHS,
        batch_size=config["batch_size"],
        callbacks=[early_stopping],
        verbose=0
    )

    training_time = time.perf_counter() - start_time

    # Predict on internal validation
    probabilities = model.predict(
        X_inner_val_ann,
        verbose=0
    ).ravel()

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Calculate evaluation metrics
    scores = {
        "Accuracy": float(
            accuracy_score(y_inner_val, predictions)
        ),
        "Precision": float(
            precision_score(
                y_inner_val,
                predictions,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_inner_val,
                predictions,
                zero_division=0
            )
        ),
        "F1-score": float(
            f1_score(
                y_inner_val,
                predictions,
                zero_division=0
            )
        ),
        "ROC-AUC": float(
            roc_auc_score(
                y_inner_val,
                probabilities
            )
        ),
        "PR-AUC": float(
            average_precision_score(
                y_inner_val,
                probabilities
            )
        )
    }

    # Identify best epoch based on validation loss
    best_epoch = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    epochs_trained = len(
        history.history["loss"]
    )

    best_val_loss = float(
        min(history.history["val_loss"])
    )

    # Store candidate results
    trial_results.append({
        "config_id": config_id,
        "hidden_units": str(config["hidden_units"]),
        "dropout_rate": config["dropout_rate"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "best_val_loss": best_val_loss,
        **scores,
        "training_time_seconds": float(training_time)
    })

    # Store training history
    trial_histories[config_id] = pd.DataFrame(
        history.history
    )

    print(
        f"F1-score: {scores['F1-score']:.4f} | "
        f"ROC-AUC: {scores['ROC-AUC']:.4f} | "
        f"PR-AUC: {scores['PR-AUC']:.4f}"
    )

    print(
        f"Best Epoch: {best_epoch} | "
        f"Epochs Trained: {epochs_trained} | "
        f"Training Time: {training_time:.3f}s",
        flush=True
    )

    # Release model memory
    del model
    gc.collect()


# ==========================================
# SELECT BEST FNN CONFIGURATION
# ==========================================

search_time = time.perf_counter() - search_start

# Convert results to DataFrame
results_df = pd.DataFrame(trial_results)

# Primary selection: highest F1-score
# Tie-breakers: higher PR-AUC, then lower val_loss
ranked_results = results_df.sort_values(
    by=["F1-score", "PR-AUC", "best_val_loss"],
    ascending=[False, False, True]
)

best_row = ranked_results.iloc[0]

best_config_id = int(best_row["config_id"])
best_config = ann_configs[best_config_id - 1]
best_epoch = int(best_row["best_epoch"])

print("\nFNN Hyperparameter Tuning Completed!")

print("\nBest Candidate ID:", best_config_id)
print("Best Hyperparameters:", best_config)

print(
    "Best Internal Validation F1-score:",
    f"{best_row['F1-score']:.4f}"
)

print("Best Epoch:", best_epoch)

print(
    "Total Tuning Time:",
    f"{search_time:.3f} seconds"
)


# ==========================================
# SAVE FNN V2 TUNING RESULTS
# ==========================================

results_path = (
    results_folder / "ann_tuning_results_v2.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

# Save history of the selected candidate
selected_history = trial_histories[
    best_config_id
].copy()

selected_history.insert(
    0,
    "epoch",
    range(1, len(selected_history) + 1)
)

selected_history.to_csv(
    results_folder / "ann_internal_history_v2.csv",
    index=False
)

print("\nFNN V2 Tuning Results Saved!")
print("Results:", results_path.name)
print("History: ann_internal_history_v2.csv")





# ==========================================
# STEP 17D.V2.5: FINAL FNN TRAINING
# ==========================================

print("\nSTEP 17D.V2.5: Final FNN Training")

# Display selected configuration
print("\nSelected Hyperparameters:")
print("Hidden Units:", best_config["hidden_units"])
print("Dropout Rate:", best_config["dropout_rate"])
print("Learning Rate:", best_config["learning_rate"])
print("Batch Size:", best_config["batch_size"])
print("Selected Epochs:", best_epoch)


# ==========================================
# PREPROCESS FULL TRAINING DATA
# ==========================================

# Create a fresh preprocessing pipeline
final_preprocessor = clone(ann_preprocessor)

# Fit preprocessing using full training data only
X_train_final = final_preprocessor.fit_transform(
    X_train
).astype("float32")

# Convert target to float32
y_train_final = y_train.to_numpy(
    dtype="float32"
)

# Check preprocessed data
assert np.isfinite(X_train_final).all(), (
    "Invalid values in final training data."
)

print("\nFinal Training Data:")
print("Training Shape:", X_train_final.shape)
print("Training Target:", y_train_final.shape)


# ==========================================
# BUILD SELECTED FNN MODEL
# ==========================================

# Clear previous TensorFlow session
tf.keras.backend.clear_session()

# Reset random seed
tf.keras.utils.set_random_seed(SEED)

# Build new model with selected hyperparameters
final_ann_model = build_ann(
    input_dim=X_train_final.shape[1],
    hidden_units=best_config["hidden_units"],
    dropout_rate=best_config["dropout_rate"],
    learning_rate=best_config["learning_rate"]
)

print("\nSelected FNN Architecture:")
final_ann_model.summary()


# ==========================================
# TRAIN SELECTED MODEL
# ==========================================

# Train on full training data using selected epoch count
# Do not use external validation data during training

start_time = time.perf_counter()

final_history = final_ann_model.fit(
    X_train_final,
    y_train_final,
    epochs=best_epoch,
    batch_size=best_config["batch_size"],
    verbose=1,
    shuffle=True
)

final_training_time = (
    time.perf_counter() - start_time
)

print("\nFinal FNN Training Completed!")

print(
    "Training Time:",
    f"{final_training_time:.3f} seconds"
)

print("Epochs Trained:", len(final_history.history["loss"]))


# ==========================================
# SAVE SELECTED FNN MODEL
# ==========================================

model_path = (
    models_folder / "ann_selected_v2.keras"
)

preprocessor_path = (
    models_folder / "ann_preprocessor_v2.joblib"
)

# Save trained FNN model
final_ann_model.save(
    model_path
)

# Save fitted preprocessing pipeline
joblib.dump(
    final_preprocessor,
    preprocessor_path
)


# ==========================================
# SAVE FINAL TRAINING HISTORY
# ==========================================

training_history_df = pd.DataFrame(
    final_history.history
)

training_history_df.insert(
    0,
    "epoch",
    range(1, len(training_history_df) + 1)
)

history_path = (
    results_folder / "ann_training_history_v2.csv"
)

training_history_df.to_csv(
    history_path,
    index=False
)

print("\nFNN V2 Files Saved Successfully!")

print("Model:", model_path.name)
print("Preprocessor:", preprocessor_path.name)
print("Training History:", history_path.name)

print("\nOriginal FNN V1 Files Were Not Overwritten.")




# ==========================================
# STEP 17D.V2.6: FNN VALIDATION EVALUATION
# ==========================================

print("\nSTEP 17D.V2.6: FNN Validation Evaluation")


# ==========================================
# EVALUATE FNN V2
# ==========================================

# Apply V2 preprocessing to validation data
X_val_v2 = final_preprocessor.transform(
    X_val
).astype("float32")

y_val_final = y_val.to_numpy(dtype="int32")

# Check validation data
assert np.isfinite(X_val_v2).all(), (
    "Invalid values in V2 validation data."
)

# Measure inference time
start_time = time.perf_counter()

# Predict cancellation probabilities
v2_probabilities = final_ann_model.predict(
    X_val_v2,
    verbose=0
).ravel()

# Convert probabilities into predictions
v2_predictions = (
    v2_probabilities >= THRESHOLD
).astype(int)

v2_inference_time = time.perf_counter() - start_time


# ==========================================
# CALCULATE SIX EVALUATION METRICS
# ==========================================

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "F1-score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "ROC-AUC": float(
            roc_auc_score(y_true, probabilities)
        ),
        "PR-AUC": float(
            average_precision_score(
                y_true,
                probabilities
            )
        )
    }


v2_results = calculate_metrics(
    y_val_final,
    v2_predictions,
    v2_probabilities
)

print("\nFNN Tuned V2 Validation Results:")

for metric, value in v2_results.items():
    print(f"{metric}: {value:.4f}")

print(
    "\nV2 Validation Inference Time:",
    f"{v2_inference_time:.3f} seconds"
)


# ==========================================
# SAVE FNN V2 VALIDATION RESULTS
# ==========================================

validation_df = pd.DataFrame([{
    "Model": "FNN",
    "Version": "Tuned V2",
    **v2_results
}])

validation_path = (
    results_folder / "ann_validation_results_v2.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)

print("\nV2 Validation Results Saved!")
print("File:", validation_path.name)


# ==========================================
# STEP 17D.V2.7: EVALUATE EXISTING FNN V1
# ==========================================

print("\nSTEP 17D.V2.7: Evaluate Existing FNN V1")

# Load previously saved V1 model
v1_model = tf.keras.models.load_model(
    models_folder / "ann_selected_v1.keras",
    compile=False
)

# Load previously fitted V1 preprocessor
v1_preprocessor = joblib.load(
    models_folder / "ann_preprocessor_v1.joblib"
)

# Transform validation data using V1 preprocessing
X_val_v1 = v1_preprocessor.transform(
    X_val
).astype("float32")

assert np.isfinite(X_val_v1).all(), (
    "Invalid values in V1 validation data."
)

# Get V1 predictions
v1_probabilities = v1_model.predict(
    X_val_v1,
    verbose=0
).ravel()

v1_predictions = (
    v1_probabilities >= THRESHOLD
).astype(int)

# Calculate V1 metrics using same evaluation method
v1_results = calculate_metrics(
    y_val_final,
    v1_predictions,
    v1_probabilities
)

print("\nFNN Tuned V1 Validation Results:")

for metric, value in v1_results.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# STEP 17D.V2.8: LOAD DEFAULT BASELINE
# ==========================================

print("\nSTEP 17D.V2.8: Load Default FNN Baseline")

default_df = pd.read_csv(
    results_folder / "default_baseline_results.csv"
)

# Find the FNN/ANN baseline row
model_names = default_df["Model"].astype(str)

fnn_mask = model_names.str.contains(
    r"\bFNN\b|\bANN\b|Neural",
    case=False,
    regex=True,
    na=False
)

matching_baselines = default_df.loc[fnn_mask]

if len(matching_baselines) != 1:
    raise ValueError(
        "Expected one FNN baseline row. "
        f"Available models: {model_names.tolist()}"
    )

default_fnn = matching_baselines.iloc[0]

print("Default Baseline Found:", default_fnn["Model"])


# ==========================================
# STEP 17D.V2.9: COMPARE DEFAULT, V1 AND V2
# ==========================================

print("\nSTEP 17D.V2.9: FNN Model Comparison")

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

    # Default baseline CSV uses PR-AUC (AP)
    default_column = (
        "PR-AUC (AP)"
        if metric == "PR-AUC"
        else metric
    )

    default_value = float(
        default_fnn[default_column]
    )

    v1_value = float(
        v1_results[metric]
    )

    v2_value = float(
        v2_results[metric]
    )

    comparison_rows.append({
        "Metric": metric,
        "Default": default_value,
        "Tuned V1": v1_value,
        "Tuned V2": v2_value,
        "V2 - V1": v2_value - v1_value,
        "V2 - Default": v2_value - default_value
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

# Save comparison results
comparison_path = (
    results_folder / "ann_v1_vs_v2_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\nFNN Comparison Saved!")
print("File:", comparison_path.name)


# ==========================================
# STEP 17D.V2.10: SAVE FNN V2 TUNING SUMMARY
# ==========================================

print("\nSTEP 17D.V2.10: Save FNN V2 Summary")

summary = {
    "model": "FNN",
    "version": "Tuned V2",
    "search_method": "Manual Grid Search",
    "validation_method": "GroupShuffleSplit",
    "n_candidates": len(ann_configs),
    "internal_validation_size": 0.20,
    "maximum_epochs": MAX_EPOCHS,
    "early_stopping_patience": PATIENCE,
    "best_config_id": best_config_id,
    "best_config": best_config,
    "best_epoch": best_epoch,
    "best_internal_validation_f1": float(
        best_row["F1-score"]
    ),
    "best_internal_validation_loss": float(
        best_row["best_val_loss"]
    ),
    "validation_threshold": THRESHOLD,
    "validation_metrics": v2_results,
    "previous_v1_metrics": v1_results,
    "tuning_time_seconds": float(search_time),
    "final_training_time_seconds": float(
        final_training_time
    ),
    "inference_time_seconds": float(
        v2_inference_time
    )
}

summary_path = (
    results_folder / "ann_tuning_summary_v2.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=4
    )

print("\nFNN V2 Summary Saved!")
print("File:", summary_path.name)


# ==========================================
# STEP 17D.V2.11: FINAL STATUS
# ==========================================

print("\n==========================================")
print("FNN HYPERPARAMETER TUNING V2 COMPLETED")
print("==========================================")

print("\nBest Hyperparameters:")
print(best_config)

print("\nBest Internal Validation F1:")
print(f"{float(best_row['F1-score']):.4f}")

print("\nExternal Validation F1 Comparison:")

default_f1 = float(default_fnn["F1-score"])
v1_f1 = float(v1_results["F1-score"])
v2_f1 = float(v2_results["F1-score"])

print(f"Default:  {default_f1:.4f}")
print(f"Tuned V1: {v1_f1:.4f}")
print(f"Tuned V2: {v2_f1:.4f}")

print(f"\nV2 vs V1 F1 Difference: {v2_f1 - v1_f1:+.4f}")
print(f"V2 vs Default F1 Difference: {v2_f1 - default_f1:+.4f}")

print("\nAll V2 Results Saved Successfully!")
print("Original V1 Files Were Not Overwritten.")
