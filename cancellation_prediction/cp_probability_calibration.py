
# ==========================================
# STEP 19.1: CHECK MODEL FILES AND STRUCTURES
# ==========================================

import gc
import joblib
import pandas as pd

from pathlib import Path

# Project directories
project_root = Path(__file__).resolve().parent.parent

data_folder = project_root / "processed_data"

models_folder = (
    project_root / "cancellation_prediction" / "saved_models"
)

results_folder = (
    project_root / "cancellation_prediction" / "results"
)

results_folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

validation_path = data_folder / "cp_validation.csv"

if not validation_path.exists():
    raise FileNotFoundError(validation_path)

val_df = pd.read_csv(validation_path)

X_val = val_df.drop(columns=["is_canceled"])
y_val = val_df["is_canceled"]

print("\nSTEP 19.1: Probability Calibration Preparation")

print("\nValidation Dataset:")
print("Features:", X_val.shape)
print("Target:", y_val.shape)
print("Cancellation Rate:", round(y_val.mean(), 4))


# ==========================================
# CHECK ALL TUNED MODEL VERSIONS
# ==========================================

model_files = {
    "LR V1": "lr_tuned_v1.joblib",
    "LR V2": "lr_tuned_v2.joblib",
    "RF V1": "rf_tuned_v1.joblib",
    "RF V2": "rf_tuned_v2.joblib",
    "CatBoost V1": "catboost_tuned_v1.joblib",
    "CatBoost V2": "catboost_tuned_v2.joblib"
}

print("\nSaved Model Structure Check:")

for model_name, filename in model_files.items():

    file_path = models_folder / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    # Load models saved by our project
    artifact = joblib.load(file_path)

    print(f"\n{model_name}")
    print("File:", filename)
    print("Object Type:", type(artifact).__name__)

    # Inspect packaged models without printing full objects
    if isinstance(artifact, dict):

        print("Package Keys:", list(artifact.keys()))

        for key, value in artifact.items():
            print(
                f"  {key}: {type(value).__name__}"
            )

    # Release memory
    del artifact
    gc.collect()


# ==========================================
# CHECK FNN MODEL FILES
# ==========================================

fnn_files = {
    "FNN V1 Model": "ann_selected_v1.keras",
    "FNN V1 Preprocessor": "ann_preprocessor_v1.joblib",
    "FNN V2 Model": "ann_selected_v2.keras",
    "FNN V2 Preprocessor": "ann_preprocessor_v2.joblib"
}

print("\nFNN File Check:")

for name, filename in fnn_files.items():

    file_path = models_folder / filename

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    print(f"{name}: Found")


print("\nSTEP 19.1 Completed Successfully!")
print("No Models Were Retrained or Modified.")
print("Test Dataset Was Not Used.")





# ==========================================
# STEP 19.2: CALCULATE PROBABILITY METRICS
# ==========================================

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    f1_score,
    roc_auc_score,
    average_precision_score
)

print("\nSTEP 19.2: Probability Reliability Evaluation")

THRESHOLD = 0.50

calibration_results = []
calibration_bins = []


# ==========================================
# DEFINE PROBABILITY EVALUATION FUNCTION
# ==========================================

def evaluate_probabilities(model_name, probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    ).ravel()

    if len(probabilities) != len(y_val):
        raise ValueError(
            f"Prediction length mismatch: {model_name}"
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid prediction probabilities: {model_name}"
        )

    if not (
        (probabilities >= 0).all()
        and (probabilities <= 1).all()
    ):
        raise ValueError(
            f"Probabilities outside [0, 1]: {model_name}"
        )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Calculate probability and classification metrics
    result = {
        "Model": model_name,
        "Brier Score": float(
            brier_score_loss(y_val, probabilities)
        ),
        "Log Loss": float(
            log_loss(y_val, probabilities, labels=[0, 1])
        ),
        "F1-score": float(
            f1_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),
        "ROC-AUC": float(
            roc_auc_score(y_val, probabilities)
        ),
        "PR-AUC": float(
            average_precision_score(
                y_val,
                probabilities
            )
        )
    }

    calibration_results.append(result)

    # Save data for calibration curves (10 equal-width bins)
    bin_indices = np.minimum(
        (probabilities * 10).astype(int),
        9
    )

    actual_values = y_val.to_numpy()

    for bin_id in range(10):

        mask = bin_indices == bin_id
        count = int(mask.sum())

        if count == 0:
            continue

        calibration_bins.append({
            "Model": model_name,
            "Bin": bin_id + 1,
            "Count": count,
            "Mean Predicted Probability": float(
                probabilities[mask].mean()
            ),
            "Actual Cancellation Rate": float(
                actual_values[mask].mean()
            )
        })

    print(
        f"{model_name}: "
        f"Brier={result['Brier Score']:.4f}, "
        f"Log Loss={result['Log Loss']:.4f}, "
        f"F1={result['F1-score']:.4f}",
        flush=True
    )


# ==========================================
# EVALUATE LR AND RF: V1 + V2
# ==========================================

pipeline_models = {
    "LR V1": "lr_tuned_v1.joblib",
    "LR V2": "lr_tuned_v2.joblib",
    "RF V1": "rf_tuned_v1.joblib",
    "RF V2": "rf_tuned_v2.joblib"
}

for model_name, filename in pipeline_models.items():

    print(f"\nEvaluating {model_name}...", flush=True)

    model = joblib.load(
        models_folder / filename
    )

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    evaluate_probabilities(
        model_name,
        probabilities
    )

    del model, probabilities
    gc.collect()


# ==========================================
# EVALUATE CATBOOST: V1 + V2
# ==========================================

def prepare_catboost_validation(package, X):

    feature_columns = package["feature_columns"]
    categorical_features = set(
        package["categorical_features"]
    )
    numeric_medians = package["numeric_medians"]

    # Preserve the original training feature order
    missing_columns = (
        set(feature_columns) - set(X.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing CatBoost features: {missing_columns}"
        )

    X_processed = X.loc[
        :,
        feature_columns
    ].copy()

    for column in feature_columns:

        if column in categorical_features:

            X_processed[column] = (
                X_processed[column]
                .fillna("Unknown")
                .astype(str)
            )

        else:

            X_processed[column] = pd.to_numeric(
                X_processed[column],
                errors="coerce"
            )

            if X_processed[column].isna().any():

                if column not in numeric_medians:
                    raise ValueError(
                        f"Missing median for: {column}"
                    )

                X_processed[column] = (
                    X_processed[column].fillna(
                        numeric_medians[column]
                    )
                )

    return X_processed


catboost_models = {
    "CatBoost V1": "catboost_tuned_v1.joblib",
    "CatBoost V2": "catboost_tuned_v2.joblib"
}

for model_name, filename in catboost_models.items():

    print(f"\nEvaluating {model_name}...", flush=True)

    package = joblib.load(
        models_folder / filename
    )

    X_catboost = prepare_catboost_validation(
        package,
        X_val
    )

    probabilities = package["model"].predict_proba(
        X_catboost
    )[:, 1]

    evaluate_probabilities(
        model_name,
        probabilities
    )

    del package, X_catboost, probabilities
    gc.collect()


# ==========================================
# EVALUATE FNN: V1 + V2
# ==========================================

for version in ["v1", "v2"]:

    model_name = f"FNN {version.upper()}"

    print(f"\nEvaluating {model_name}...", flush=True)

    tf.keras.backend.clear_session()

    model = tf.keras.models.load_model(
        models_folder / f"ann_selected_{version}.keras",
        compile=False
    )

    preprocessor = joblib.load(
        models_folder / f"ann_preprocessor_{version}.joblib"
    )

    X_fnn = preprocessor.transform(
        X_val
    ).astype("float32")

    probabilities = model.predict(
        X_fnn,
        verbose=0
    ).ravel()

    evaluate_probabilities(
        model_name,
        probabilities
    )

    del model, preprocessor, X_fnn, probabilities

    tf.keras.backend.clear_session()
    gc.collect()


# ==========================================
# SAVE PROBABILITY EVALUATION RESULTS
# ==========================================

calibration_df = pd.DataFrame(
    calibration_results
)

bins_df = pd.DataFrame(
    calibration_bins
)

assert len(calibration_df) == 8, (
    "Expected results for eight tuned models."
)

metrics_path = (
    results_folder / "probability_calibration_metrics.csv"
)

bins_path = (
    results_folder / "probability_calibration_bins.csv"
)

calibration_df.to_csv(
    metrics_path,
    index=False
)

bins_df.to_csv(
    bins_path,
    index=False
)


# ==========================================
# DISPLAY FINAL COMPARISON
# ==========================================

print("\n==========================================")
print("PROBABILITY RELIABILITY COMPARISON")
print("==========================================")

ranked_df = calibration_df.sort_values(
    by=["Brier Score", "Log Loss"],
    ascending=[True, True]
)

print(
    ranked_df.round(4).to_string(
        index=False
    )
)

print("\nLowest Brier Score:")
print(ranked_df.iloc[0]["Model"])

print("\nFiles Saved:")
print(metrics_path.name)
print(bins_path.name)

print("\nSTEP 19.2 Completed Successfully!")
print("No Models Were Retrained.")
print("Test Dataset Was Not Used.")






# ==========================================
# STEP 19.3: GENERATE CALIBRATION CURVES
# ==========================================

import matplotlib.pyplot as plt

print("\nSTEP 19.3: Generate Calibration Curves")

# Reload saved results
calibration_df = pd.read_csv(
    results_folder / "probability_calibration_metrics.csv"
)

bins_df = pd.read_csv(
    results_folder / "probability_calibration_bins.csv"
)

# Compare V1 and V2 within each algorithm
model_groups = {
    "Logistic Regression": ["LR V1", "LR V2"],
    "Random Forest": ["RF V1", "RF V2"],
    "CatBoost": ["CatBoost V1", "CatBoost V2"],
    "FNN": ["FNN V1", "FNN V2"]
}

# Check every model has complete validation records
for versions in model_groups.values():
    for model_name in versions:

        model_bins = bins_df[
            bins_df["Model"] == model_name
        ]

        assert not model_bins.empty, (
            f"No calibration data for {model_name}"
        )

        assert model_bins["Count"].sum() == len(y_val), (
            f"Bin count mismatch for {model_name}"
        )

# Create a 2x2 figure
fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)

axes = axes.flatten()

for ax, (algorithm, versions) in zip(
    axes,
    model_groups.items()
):

    # Perfect calibration reference line
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect Calibration"
    )

    # Plot V1 and V2
    for model_name in versions:

        model_bins = bins_df[
            bins_df["Model"] == model_name
        ].sort_values("Mean Predicted Probability")

        metric_row = calibration_df[
            calibration_df["Model"] == model_name
        ].iloc[0]

        brier = metric_row["Brier Score"]

        ax.plot(
            model_bins["Mean Predicted Probability"],
            model_bins["Actual Cancellation Rate"],
            marker="o",
            linewidth=2,
            markersize=5,
            label=f"{model_name} (Brier={brier:.4f})"
        )

    ax.set_title(algorithm)

    ax.set_xlabel(
        "Mean Predicted Cancellation Probability"
    )

    ax.set_ylabel(
        "Actual Cancellation Rate"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(
        alpha=0.25
    )

    ax.legend(
        fontsize=9
    )

fig.suptitle(
    "Hotel Booking Cancellation - Calibration Curves",
    fontsize=15
)

plt.tight_layout()

# Save figure
curve_path = (
    results_folder / "probability_calibration_curves.png"
)

fig.savefig(
    curve_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("\nCalibration Curves Generated Successfully!")
print("Saved:", curve_path.name)

print("\nSTEP 19.3 Completed!")
print("No Models Were Retrained.")
print("Test Dataset Was Not Used.")
