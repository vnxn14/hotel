import time
from pathlib import Path

import joblib
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype, is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GNB_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = GNB_DIR / "saved_models"
RESULTS_DIR = GNB_DIR / "results"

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

    X_train = train_df.drop(columns=["is_canceled"])
    X_val = val_df.drop(columns=["is_canceled"])
    y_train = train_df["is_canceled"]
    y_val = val_df["is_canceled"]

    if X_train.shape[1] != 29 or X_val.shape[1] != 29:
        raise ValueError(
            "The dataset contract requires exactly 29 input features; "
            f"found train={X_train.shape[1]}, validation={X_val.shape[1]}."
        )
    if X_train.columns.tolist() != X_val.columns.tolist():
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


def build_gnb_pipeline(X_train):
    numerical_columns = [
        column for column in X_train.columns
        if is_numeric_dtype(X_train[column].dtype) and not is_bool_dtype(X_train[column].dtype)
    ]
    categorical_columns = [
        column for column in X_train.columns
        if (
            is_object_dtype(X_train[column].dtype)
            or is_string_dtype(X_train[column].dtype)
            or isinstance(X_train[column].dtype, pd.CategoricalDtype)
            or is_bool_dtype(X_train[column].dtype)
        )
    ]

    handled_columns = set(numerical_columns + categorical_columns)
    unsupported = [column for column in X_train.columns if column not in handled_columns]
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
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        sparse_threshold=0,
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", GaussianNB()),
    ])


def evaluate_model(model, X_val, y_val):
    probabilities = model.predict_proba(X_val)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not contain Class 1.")

    class_one_index = classes.index(1)
    p_cancel = probabilities[:, class_one_index]
    y_pred = (p_cancel >= 0.50).astype(int)

    if not (pd.Series(p_cancel).between(0, 1).all()):
        raise ValueError("predict_proba() returned invalid probability values outside [0, 1].")

    return {
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1-score": f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, p_cancel),
        "PR-AUC (AP)": average_precision_score(y_val, p_cancel),
    }


def main():
    _, _, X_train, y_train, X_val, y_val = load_datasets()

    model_path = MODEL_DIR / "gnb_default.joblib"
    results_path = RESULTS_DIR / "gnb_default_results.csv"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pipeline = build_gnb_pipeline(X_train)

    training_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    training_time = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    metrics = evaluate_model(pipeline, X_val, y_val)
    inference_time = time.perf_counter() - inference_start

    joblib.dump(pipeline, model_path)

    overall_score = sum(metrics.values()) / len(metrics) * 100
    result_row = {
        "Model": "Gaussian Naive Bayes",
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
    print("\nDefault Gaussian Naive Bayes Validation Metrics:")
    for metric_name in METRIC_NAMES:
        print(f"{metric_name}: {metrics[metric_name]:.6f}")
    print(f"Overall Score: {overall_score:.6f}")
    print(f"Training time: {training_time:.6f} seconds")
    print(f"Inference time: {inference_time:.6f} seconds")
    print(f"Saved model: {model_path.resolve()}")
    print(f"Saved results: {results_path.resolve()}")


if __name__ == "__main__":
    main()