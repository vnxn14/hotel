import json
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn import config_context
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

try:
    import knn_default
except ImportError:
    from additional_models import knn_default


PROJECT_ROOT = knn_default.PROJECT_ROOT
KNN_DIR = knn_default.KNN_DIR
DATA_DIR = knn_default.DATA_DIR
MODEL_DIR = knn_default.MODEL_DIR
RESULTS_DIR = knn_default.RESULTS_DIR

METRIC_NAMES = knn_default.METRIC_NAMES
PARAM_GRID = {
    "model__n_neighbors": [5, 15, 31],
    "model__weights": ["uniform", "distance"],
}


def load_default_results():
    default_path = RESULTS_DIR / "knn_default_results.csv"
    if not default_path.is_file():
        raise FileNotFoundError(
            f"{default_path.resolve()} is missing. Run "
            f"{(KNN_DIR / 'knn_default.py').resolve()} first."
        )

    default_df = pd.read_csv(default_path)
    required_columns = ["Model", "Version"] + METRIC_NAMES + ["Overall Score"]
    missing = [
        column for column in required_columns if column not in default_df.columns
    ]
    if missing:
        raise ValueError(
            "Default results file is invalid; missing columns: "
            + ", ".join(missing)
        )
    if len(default_df) != 1:
        raise ValueError(
            "Default results file must contain exactly one row, "
            f"found {len(default_df)}."
        )
    if default_df.iloc[0]["Model"] != "K-Nearest Neighbors":
        raise ValueError("Default results file has an unexpected Model value.")
    if default_df.iloc[0]["Version"] != "Default":
        raise ValueError("Default results file has an unexpected Version value.")

    return default_df


def compare_results(default_df, tuned_metrics, tuned_overall_score):
    comparison_rows = []
    default_row = default_df.iloc[0]

    for metric_name in METRIC_NAMES + ["Overall Score"]:
        default_value = float(default_row[metric_name])
        tuned_value = (
            float(tuned_overall_score)
            if metric_name == "Overall Score"
            else float(tuned_metrics[metric_name])
        )
        comparison_rows.append({
            "Model": "K-Nearest Neighbors",
            "Metric": metric_name,
            "Default": default_value,
            "Tuned / Selected": tuned_value,
            "Difference": tuned_value - default_value,
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = RESULTS_DIR / "knn_default_vs_tuned_v1_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    return comparison_df, comparison_path


def verify_loaded_model(model_path, fitted_pipeline, X_val, y_val):
    loaded_pipeline = joblib.load(model_path)
    if not hasattr(loaded_pipeline, "predict_proba"):
        raise RuntimeError("Loaded model does not support predict_proba().")

    sample = X_val.iloc[:5].copy()
    loaded_probabilities = loaded_pipeline.predict_proba(sample)
    saved_probabilities = fitted_pipeline.predict_proba(sample)
    if not np.isfinite(loaded_probabilities).all():
        raise RuntimeError("Loaded model returned non-finite probabilities.")
    if not np.logical_and(
        loaded_probabilities >= 0.0, loaded_probabilities <= 1.0
    ).all():
        raise RuntimeError("Loaded model returned probabilities outside [0, 1].")
    if not np.allclose(loaded_probabilities, saved_probabilities, atol=1e-12):
        raise RuntimeError("Loaded model predictions differ from pre-save predictions.")

    loaded_metrics, loaded_pred, loaded_p_cancel = knn_default.evaluate_model(
        loaded_pipeline, X_val, y_val
    )
    return loaded_metrics, loaded_pred, loaded_p_cancel


def main():
    default_df = load_default_results()
    _, _, X_train, y_train, X_val, y_val = knn_default.load_datasets()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_groups = pd.util.hash_pandas_object(X_train, index=False)
    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42,
    )
    search = GridSearchCV(
        estimator=knn_default.build_knn_pipeline(X_train),
        param_grid=PARAM_GRID,
        scoring="f1",
        cv=cv,
        refit=True,
        error_score="raise",
        n_jobs=1,
        pre_dispatch=1,
        return_train_score=False,
    )

    search_start = time.perf_counter()
    with config_context(working_memory=64):
        search.fit(X_train, y_train, groups=train_groups)
    search_time = time.perf_counter() - search_start

    tuned_pipeline = search.best_estimator_
    inference_start = time.perf_counter()
    with config_context(working_memory=64):
        tuned_metrics, y_pred, p_cancel = knn_default.evaluate_model(
            tuned_pipeline, X_val, y_val
        )
    inference_time = time.perf_counter() - inference_start
    tuned_overall_score = (
        sum(tuned_metrics.values()) / len(tuned_metrics) * 100.0
    )

    model_path = MODEL_DIR / "knn_tuned_v1.joblib"
    tuned_results_path = RESULTS_DIR / "knn_tuned_v1_results.csv"
    cv_results_path = RESULTS_DIR / "knn_cv_results_v1.csv"
    summary_path = RESULTS_DIR / "knn_tuning_summary_v1.json"

    joblib.dump(tuned_pipeline, model_path)
    verify_loaded_model(model_path, tuned_pipeline, X_val, y_val)

    tuned_row = {
        "Model": "K-Nearest Neighbors",
        "Version": "Tuned V1",
        **tuned_metrics,
        "Overall Score": tuned_overall_score,
        "Training Time (s)": search_time,
        "Inference Time (s)": inference_time,
    }
    pd.DataFrame([tuned_row]).to_csv(tuned_results_path, index=False)

    cv_results = pd.DataFrame(search.cv_results_)
    if len(cv_results) != 6:
        raise RuntimeError(
            f"Expected 6 GridSearchCV candidates, found {len(cv_results)}."
        )
    split_columns = [
        "split0_test_score", "split1_test_score", "split2_test_score"
    ]
    missing_splits = [column for column in split_columns if column not in cv_results]
    if missing_splits:
        raise RuntimeError(
            "GridSearchCV CV results are missing split scores: "
            + ", ".join(missing_splits)
        )
    cv_results.to_csv(cv_results_path, index=False)

    best_index = int(search.best_index_)
    best_mean_f1 = float(search.best_score_)
    best_std_f1 = float(cv_results.iloc[best_index]["std_test_score"])

    comparison_df, comparison_path = compare_results(
        default_df, tuned_metrics, tuned_overall_score
    )
    if len(comparison_df) != 7:
        raise RuntimeError(
            f"Expected 7 comparison metric rows, found {len(comparison_df)}."
        )

    _, loaded_pred, loaded_p_cancel = verify_loaded_model(
        model_path, tuned_pipeline, X_val, y_val
    )
    if not np.array_equal(loaded_pred, y_pred):
        raise RuntimeError("Loaded tuned model validation predictions differ.")
    if not np.allclose(loaded_p_cancel, p_cancel, atol=1e-12):
        raise RuntimeError("Loaded tuned model probabilities differ.")

    summary = {
        "model": "K-Nearest Neighbors",
        "version": "Tuned V1",
        "GridSearchCV": True,
        "search_method": "GridSearchCV",
        "parameter_grid": PARAM_GRID,
        "number_of_candidates": 6,
        "CV_name": "StratifiedGroupKFold",
        "CV_folds": 3,
        "shuffle": True,
        "random_state": 42,
        "scoring": "f1",
        "selected_best_hyperparameters": search.best_params_,
        "best_mean_cv_f1": best_mean_f1,
        "best_std_cv_f1": best_std_f1,
        "best_index": best_index,
        "threshold": 0.50,
        "six_external_validation_metrics": tuned_metrics,
        "all_six_final_external_validation_metrics": tuned_metrics,
        "Overall_Score": tuned_overall_score,
        "Overall Score": tuned_overall_score,
        "training_size": int(len(X_train)),
        "validation_size": int(len(X_val)),
        "raw_input_features": knn_default.FEATURE_COLUMNS,
        "raw_input_feature_count": 29,
        "search_time_seconds": search_time,
        "full_validation_inference_time_seconds": inference_time,
        "python_version": sys.version,
        "python_platform": platform.platform(),
        "scikit_learn_version": sklearn.__version__,
        "relative_output_paths": {
            "model": "additional_models/saved_models/knn_tuned_v1.joblib",
            "tuned_results": "additional_models/results/knn_tuned_v1_results.csv",
            "cv_results": "additional_models/results/knn_cv_results_v1.csv",
            "summary": "additional_models/results/knn_tuning_summary_v1.json",
            "comparison": "additional_models/results/knn_default_vs_tuned_v1_comparison.csv",
        },
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=4)

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    ).ravel()

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"GridSearchCV candidates tested: {len(cv_results)}")
    print(f"Cross-validation folds: 3")
    print(f"Best hyperparameters: {search.best_params_}")
    print(f"Best mean 3-fold CV F1: {best_mean_f1:.6f}")
    print(f"Best std 3-fold CV F1: {best_std_f1:.6f}")
    print("\nTuned V1 KNN Validation Metrics:")
    for metric_name in METRIC_NAMES:
        print(f"{metric_name}: {tuned_metrics[metric_name]:.6f}")
    print(f"Overall Score: {tuned_overall_score:.6f}")
    print(f"Total predicted positives: {int(np.sum(y_pred))}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Search time: {search_time:.6f} seconds")
    print(f"Full-validation inference time: {inference_time:.6f} seconds")
    print(f"Saved model: {model_path.resolve()}")
    print(f"Saved tuned results: {tuned_results_path.resolve()}")
    print(f"Saved CV results: {cv_results_path.resolve()}")
    print(f"Saved tuning summary: {summary_path.resolve()}")
    print(f"Saved comparison: {comparison_path.resolve()}")
    print("Loaded Pipeline verification: passed")


if __name__ == "__main__":
    main()
