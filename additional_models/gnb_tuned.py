import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

try:
    import gnb_default
except ImportError:
    from additional_models import gnb_default


PROJECT_ROOT = gnb_default.PROJECT_ROOT
GNB_DIR = gnb_default.GNB_DIR
DATA_DIR = gnb_default.DATA_DIR
MODEL_DIR = gnb_default.MODEL_DIR
RESULTS_DIR = gnb_default.RESULTS_DIR

METRIC_NAMES = gnb_default.METRIC_NAMES
PARAM_GRID = {
    "model__var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
}


def load_default_results():
    default_path = RESULTS_DIR / "gnb_default_results.csv"
    if not default_path.is_file():
        raise FileNotFoundError(
            f"{default_path.resolve()} is missing. Run "
            f"{(GNB_DIR / 'gnb_default.py').resolve()} first."
        )

    default_df = pd.read_csv(default_path)
    required_columns = ["Model", "Version"] + METRIC_NAMES + ["Overall Score"]
    missing = [column for column in required_columns if column not in default_df.columns]
    if missing:
        raise ValueError(
            "Default results file is invalid; missing columns: " + ", ".join(missing)
        )
    if len(default_df) != 1:
        raise ValueError(
            "Default results file must contain exactly one row, "
            f"found {len(default_df)}."
        )
    if default_df.iloc[0]["Model"] != "Gaussian Naive Bayes":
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
            "Model": "Gaussian Naive Bayes",
            "Metric": metric_name,
            "Default": default_value,
            "Tuned / Selected": tuned_value,
            "Difference": tuned_value - default_value,
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = RESULTS_DIR / "gnb_default_vs_tuned_v1_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    return comparison_df, comparison_path


def main():
    default_df = load_default_results()
    _, _, X_train, y_train, X_val, y_val = gnb_default.load_datasets()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pipeline = gnb_default.build_gnb_pipeline(X_train)
    train_groups = pd.util.hash_pandas_object(X_train, index=False)

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring="f1",
        cv=cv,
        refit=True,
        error_score="raise",
        n_jobs=1,
    )

    tuning_start = time.perf_counter()
    search.fit(X_train, y_train, groups=train_groups)
    tuning_time = time.perf_counter() - tuning_start

    tuned_pipeline = search.best_estimator_
    inference_start = time.perf_counter()
    tuned_metrics = gnb_default.evaluate_model(tuned_pipeline, X_val, y_val)
    inference_time = time.perf_counter() - inference_start
    tuned_overall_score = sum(tuned_metrics.values()) / len(tuned_metrics) * 100

    model_path = MODEL_DIR / "gnb_tuned_v1.joblib"
    tuned_results_path = RESULTS_DIR / "gnb_tuned_v1_results.csv"
    cv_results_path = RESULTS_DIR / "gnb_cv_results_v1.csv"
    summary_path = RESULTS_DIR / "gnb_tuning_summary_v1.json"

    joblib.dump(tuned_pipeline, model_path)

    tuned_row = {
        "Model": "Gaussian Naive Bayes",
        "Version": "Tuned V1",
        **tuned_metrics,
        "Overall Score": tuned_overall_score,
        "Tuning Time (s)": tuning_time,
        "Inference Time (s)": inference_time,
    }
    pd.DataFrame([tuned_row]).to_csv(tuned_results_path, index=False)

    cv_results = pd.DataFrame(search.cv_results_)
    if len(cv_results) != 7:
        raise RuntimeError(
            f"Expected 7 GridSearchCV candidates, found {len(cv_results)}."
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

    summary = {
        "model": "Gaussian Naive Bayes",
        "version": "Tuned V1",
        "search_method": "GridSearchCV",
        "cross_validation": "StratifiedGroupKFold",
        "folds": 3,
        "shuffle": True,
        "random_state": 42,
        "scoring": "f1",
        "candidate_count": 7,
        "search_grid": {
            "model__var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
        },
        "best_params": search.best_params_,
        "best_var_smoothing": float(search.best_params_["model__var_smoothing"]),
        "best_mean_cv_f1": best_mean_f1,
        "best_std_cv_f1": best_std_f1,
        "threshold": 0.50,
        "validation_metrics": tuned_metrics,
        "six_external_validation_metrics": tuned_metrics,
        "overall_score": tuned_overall_score,
        "tuning_time_seconds": tuning_time,
        "inference_time_seconds": inference_time,
        "output_paths": {
            "model": str(model_path.resolve()),
            "tuned_results": str(tuned_results_path.resolve()),
            "cv_results": str(cv_results_path.resolve()),
            "comparison": str(comparison_path.resolve()),
        },
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=4)

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Input features: {X_train.shape[1]}")
    print(f"GridSearchCV candidates tested: {len(cv_results)}")
    print(f"Best var_smoothing: {search.best_params_['model__var_smoothing']}")
    print(f"Best mean 3-fold CV F1: {best_mean_f1:.6f}")
    print(f"Best std 3-fold CV F1: {best_std_f1:.6f}")
    print("\nTuned V1 Gaussian Naive Bayes Validation Metrics:")
    for metric_name in METRIC_NAMES:
        print(f"{metric_name}: {tuned_metrics[metric_name]:.6f}")
    print(f"Overall Score: {tuned_overall_score:.6f}")
    print(f"Tuning time: {tuning_time:.6f} seconds")
    print(f"Inference time: {inference_time:.6f} seconds")
    print(f"Saved model: {model_path.resolve()}")
    print(f"Saved tuned results: {tuned_results_path.resolve()}")
    print(f"Saved CV results: {cv_results_path.resolve()}")
    print(f"Saved tuning summary: {summary_path.resolve()}")
    print(f"Saved comparison: {comparison_path.resolve()}")


if __name__ == "__main__":
    main()