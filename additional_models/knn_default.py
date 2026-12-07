import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNN_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = KNN_DIR / "saved_models"
RESULTS_DIR = KNN_DIR / "results"

FEATURE_COLUMNS = [
    "hotel",
    "lead_time", "deposit_type", "market_segment", "distribution_channel", "customer_type",
    "arrival_month_num", "arrival_date_day_of_month", "arrival_season", "is_weekend_arrival",
    "stays_in_weekend_nights", "stays_in_week_nights", "total_stay_nights", "weekend_stay_ratio",
    "adults", "children", "babies", "total_guests", "has_children", "country", "meal",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "has_booking_history", "historical_cancellation_rate",
    "reserved_room_type", "has_agent", "has_company",
]

METRIC_NAMES = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC (AP)",
]


def load_datasets():
    train_path = DATA_DIR / "cp_train.csv"
    val_path = DATA_DIR / "cp_validation.csv"

    missing = [str(path) for path in (train_path, val_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required dataset file(s): " + ", ".join(missing)
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    if "is_canceled" not in train_df.columns or "is_canceled" not in val_df.columns:
        raise ValueError("Both datasets must contain the 'is_canceled' target column.")

    train_input_columns = [column for column in train_df.columns if column != "is_canceled"]
    val_input_columns = [column for column in val_df.columns if column != "is_canceled"]
    if train_input_columns != FEATURE_COLUMNS:
        raise ValueError(
            "Training input feature columns do not exactly match the required 29-feature contract "
            "including order."
        )
    if val_input_columns != FEATURE_COLUMNS:
        raise ValueError(
            "Validation input feature columns do not exactly match the required 29-feature contract "
            "including order."
        )
    if len(FEATURE_COLUMNS) != 29:
        raise ValueError("The FEATURE_COLUMNS contract must contain exactly 29 features.")

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_val = val_df[FEATURE_COLUMNS].copy()
    y_train = train_df["is_canceled"].copy()
    y_val = val_df["is_canceled"].copy()

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Training and validation feature names or column order do not match.")
    if "is_canceled" in X_train.columns or "is_canceled" in X_val.columns:
        raise ValueError("'is_canceled' must not be included as an input feature.")

    for name, y in (("training", y_train), ("validation", y_val)):
        if y.isna().any():
            raise ValueError(f"The {name} target contains missing values.")
        unique_values = set(y.unique().tolist())
        if not unique_values.issubset({0, 1}) or len(unique_values) != 2:
            raise ValueError(
                f"The {name} target must be binary and contain both classes 0 and 1."
            )

    return train_df, val_df, X_train, y_train, X_val, y_val


def build_knn_pipeline(X_train):
    numerical_columns = [
        column for column in X_train.columns
        if is_numeric_dtype(X_train[column].dtype)
        and not is_bool_dtype(X_train[column].dtype)
    ]
    categorical_columns = [
        column for column in X_train.columns
        if is_object_dtype(X_train[column].dtype)
        or is_string_dtype(X_train[column].dtype)
        or isinstance(X_train[column].dtype, pd.CategoricalDtype)
        or is_bool_dtype(X_train[column].dtype)
    ]

    handled_columns = set(numerical_columns + categorical_columns)
    unsupported = [
        column for column in X_train.columns if column not in handled_columns
    ]
    if unsupported:
        raise ValueError(
            "Unsupported feature dtype(s) for columns: " + ", ".join(unsupported)
        )

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        sparse_threshold=1.0,
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", KNeighborsClassifier()),
    ])


def evaluate_model(model, X_val, y_val, batch_size=128):
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    probability_batches = []
    for start in range(0, len(X_val), batch_size):
        stop = min(start + batch_size, len(X_val))
        batch_probabilities = model.predict_proba(X_val.iloc[start:stop])
        probability_batches.append(batch_probabilities)

    probabilities = np.vstack(probability_batches)
    if len(probabilities) != len(X_val):
        raise RuntimeError(
            f"Probability row count mismatch: got {len(probabilities)}, "
            f"expected {len(X_val)}."
        )
    if not np.isfinite(probabilities).all():
        raise RuntimeError("predict_proba() returned NaN or infinity.")
    if not np.logical_and(probabilities >= 0.0, probabilities <= 1.0).all():
        raise RuntimeError("predict_proba() returned values outside [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-7):
        raise RuntimeError("predict_proba() rows do not sum approximately to 1.")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not contain Class 1.")

    class_one_index = classes.index(1)
    p_cancel = probabilities[:, class_one_index]
    y_pred = (p_cancel >= 0.50).astype(int)

    return {
        "Accuracy": float(accuracy_score(y_val, y_pred)),
        "Precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_val, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_val, p_cancel)),
        "PR-AUC (AP)": float(average_precision_score(y_val, p_cancel)),
    }, y_pred, p_cancel


def verify_loaded_model(model_path, fitted_pipeline, X_val, y_val, y_pred, p_cancel):
    loaded_pipeline = joblib.load(model_path)
    if not hasattr(loaded_pipeline, "predict_proba"):
        raise RuntimeError("Loaded model does not support predict_proba().")

    sample = X_val.iloc[:5].copy()
    loaded_probabilities = loaded_pipeline.predict_proba(sample)
    saved_probabilities = fitted_pipeline.predict_proba(sample)
    if not np.isfinite(loaded_probabilities).all():
        raise RuntimeError("Loaded model returned non-finite probabilities.")
    if not np.logical_and(loaded_probabilities >= 0.0, loaded_probabilities <= 1.0).all():
        raise RuntimeError("Loaded model returned probabilities outside [0, 1].")
    if not np.allclose(loaded_probabilities, saved_probabilities, atol=1e-12):
        raise RuntimeError("Loaded model predictions differ from pre-save predictions.")

    loaded_metrics, loaded_pred, loaded_p_cancel = evaluate_model(
        loaded_pipeline, X_val, y_val
    )
    if not np.array_equal(loaded_pred, y_pred):
        raise RuntimeError("Loaded model validation predictions differ from saved predictions.")
    if not np.allclose(loaded_p_cancel, p_cancel, atol=1e-12):
        raise RuntimeError("Loaded model probabilities differ from pre-save probabilities.")
    return loaded_metrics


def main():
    _, _, X_train, y_train, X_val, y_val = load_datasets()

    model_path = MODEL_DIR / "knn_default.joblib"
    results_path = RESULTS_DIR / "knn_default_results.csv"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pipeline = build_knn_pipeline(X_train)

    training_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    training_time = time.perf_counter() - training_start

    transformed_sample = pipeline.named_steps["preprocessing"].transform(
        X_train.iloc[:32].copy()
    )
    if not sparse.issparse(transformed_sample):
        raise RuntimeError(
            "KNN preprocessing unexpectedly produced dense data for a small sample."
        )
    print("Transformed 32-row sample format: sparse CSR/CSC")
    if sparse.isspmatrix_csr(transformed_sample):
        sample_csr = transformed_sample
    else:
        sample_csr = transformed_sample.tocsr()
    if np.isnan(sample_csr.data).any() or np.isinf(sample_csr.data).any():
        raise RuntimeError("Transformed sample contains NaN or infinity.")

    inference_start = time.perf_counter()
    metrics, y_pred, p_cancel = evaluate_model(pipeline, X_val, y_val)
    inference_time = time.perf_counter() - inference_start

    joblib.dump(pipeline, model_path)
    verify_loaded_model(
        model_path, pipeline, X_val, y_val, y_pred, p_cancel
    )

    overall_score = sum(metrics.values()) / len(metrics) * 100.0
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
    result_row = {
        "Model": "K-Nearest Neighbors",
        "Version": "Default",
        **metrics,
        "Overall Score": overall_score,
        "Training Time (s)": training_time,
        "Inference Time (s)": inference_time,
    }
    pd.DataFrame([result_row]).to_csv(results_path, index=False)

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"Default model parameters: {pipeline.named_steps['model'].get_params()}")
    print("\nDefault KNN Validation Metrics:")
    for metric_name in METRIC_NAMES:
        print(f"{metric_name}: {metrics[metric_name]:.6f}")
    print(f"Overall Score: {overall_score:.6f}")
    print(f"Total predicted positives: {int(np.sum(y_pred))}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Training time: {training_time:.6f} seconds")
    print(f"Full-validation inference time: {inference_time:.6f} seconds")
    print(f"Saved model: {model_path.resolve()}")
    print(f"Saved results: {results_path.resolve()}")
    print("Loaded Pipeline verification: passed")


if __name__ == "__main__":
    main()
