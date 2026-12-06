"""Train XGBoost and Random Forest models for each hotel booking series and evaluate metrics."""
import argparse
import json
import logging
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

SERIES_NAMES = ("city", "all", "resort")
TARGET_COLUMNS = ("y_bookings", "y_room_nights")
DATE_COLUMNS = ("Date", "date", "arrival_date", "ds")
SEARCH_ITERATIONS = 100
SEARCH_BASE_SEED = 42
CV_SPLITS = 3
XGB_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [3, 4, 5, 6, 8],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
}
RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [5, 8, 10],
    "min_samples_split": [5, 10, 15],
    "min_samples_leaf": [4, 6, 8, 10],
    "max_features": ["sqrt", 0.7, 1.0],
}


def calculate_mase(y_test: pd.Series, y_pred: pd.Series, y_train: pd.Series) -> float:
    """Calculate Mean Absolute Scaled Error (MASE)."""
    mae_test = mean_absolute_error(y_test, y_pred)
    # Naive forecast on training data: predicting today using yesterday's value
    mae_naive_train = mean_absolute_error(y_train.iloc[1:], y_train.iloc[:-1])
    
    if mae_naive_train == 0:
        return np.nan
    return mae_test / mae_naive_train


def load_features(path: Path) -> pd.DataFrame:
    """Load a feature CSV and use its date column as a sorted DatetimeIndex."""
    frame = pd.read_csv(path)
    date_column = next((column for column in DATE_COLUMNS if column in frame.columns), None)
    if date_column is None and str(frame.columns[0]).startswith("Unnamed:"):
        date_column = frame.columns[0]
    if date_column is None:
        raise ValueError(f"No date column found in {path}; expected one of {DATE_COLUMNS}")

    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    if frame[date_column].isna().any():
        raise ValueError(f"Invalid or missing dates found in {path}")
    frame = frame.set_index(date_column).sort_index()
    frame.index.name = "Date"

    missing_targets = [column for column in TARGET_COLUMNS if column not in frame.columns]
    if missing_targets:
        raise ValueError(f"{path} is missing target columns: {missing_targets}")
    return frame


def train_series(series_name: str, data_dir: Path, output_dir: Path) -> list[dict]:
    """Fit regressors, save predictions, and calculate evaluation metrics."""
    search_seed = (SEARCH_BASE_SEED + zlib.crc32(series_name.encode("utf-8"))) % (2**32)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove per-series artifacts first so a failed retrain cannot leave stale
    # predictions, tuning parameters, feature importance, or loss curves.
    for filename in (
        f"preds_ml_{series_name}.csv",
        f"best_params_xgb_{series_name}.json",
        f"best_params_rf_{series_name}.json",
        f"feature_importance_xgb_{series_name}.csv",
        f"feature_importance_rf_{series_name}.csv",
        f"loss_curve_xgb_{series_name}.csv",
        f"loss_curve_rf_{series_name}.csv",
    ):
        (output_dir / filename).unlink(missing_ok=True)

    train_path = data_dir / f"ts_{series_name}_features_train.csv"
    test_path = data_dir / f"ts_{series_name}_features_test.csv"
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required feature file not found: {path}")

    train = load_features(train_path)
    test = load_features(test_path)
    feature_columns = [column for column in train.columns if column not in TARGET_COLUMNS]
    if not feature_columns:
        raise ValueError(f"No feature columns found in {train_path}")
    missing_test_features = [column for column in feature_columns if column not in test.columns]
    if missing_test_features:
        raise ValueError(f"{test_path} is missing feature columns: {missing_test_features}")

    X_train = train[feature_columns].apply(pd.to_numeric, errors="raise")
    y_train = pd.to_numeric(train["y_bookings"], errors="raise")
    X_test = test[feature_columns].apply(pd.to_numeric, errors="raise")
    y_test = pd.to_numeric(test["y_bookings"], errors="raise")

    # Lag and rolling features can be undefined at the beginning of a series.
    valid_train = X_train.notna().all(axis=1) & y_train.notna()
    dropped_rows = int((~valid_train).sum())
    X_train = X_train.loc[valid_train]
    y_train = y_train.loc[valid_train]
    if X_train.empty:
        raise ValueError(f"No complete training rows remain for series '{series_name}'")
    if X_test.isna().any().any():
        raise ValueError(f"Test features in {test_path} contain missing values")

    # Pure defaults (apart from the seed) establish the before-tuning baseline.
    xgb_baseline = XGBRegressor(random_state=42)
    rf_baseline = RandomForestRegressor(random_state=42)
    xgb_baseline.fit(X_train, y_train)
    rf_baseline.fit(X_train, y_train)

    if len(X_train) < 3:
        raise ValueError(f"At least 3 complete training rows are required to tune '{series_name}'")
    cv = TimeSeriesSplit(n_splits=min(CV_SPLITS, len(X_train) - 1))
    searches = {
        "xgb": RandomizedSearchCV(
            estimator=XGBRegressor(random_state=42, n_jobs=-1),
            param_distributions=XGB_PARAM_DISTRIBUTIONS,
            n_iter=SEARCH_ITERATIONS,
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=search_seed,
            n_jobs=1,
            refit=True,
        ),
        "rf": RandomizedSearchCV(
            estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
            param_distributions=RF_PARAM_DISTRIBUTIONS,
            n_iter=SEARCH_ITERATIONS,
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=search_seed,
            n_jobs=1,
            refit=True,
            return_train_score=True,
        ),
    }
    for name, search in searches.items():
        logging.info("Tuning %s for %s (%s randomized candidates)", name, series_name, SEARCH_ITERATIONS)
        search.fit(X_train, y_train)
        with (output_dir / f"best_params_{name}_{series_name}.json").open("w", encoding="utf-8") as param_file:
            json.dump(search.best_params_, param_file, indent=2, sort_keys=True)

    xgb_model = XGBRegressor(
        **searches["xgb"].best_params_,
        random_state=42,
        n_jobs=-1,
        eval_metric="mae",
    )
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False,
    )
    xgb_history = xgb_model.evals_result()
    xgb_train_loss = xgb_history["validation_0"]["mae"]
    xgb_test_loss = xgb_history["validation_1"]["mae"]
    pd.DataFrame({
        "Iteration": np.arange(1, len(xgb_train_loss) + 1),
        "Train_Loss": xgb_train_loss,
        "Test_Loss": xgb_test_loss,
    }).to_csv(output_dir / f"loss_curve_xgb_{series_name}.csv", index=False)

    rf_model = searches["rf"].best_estimator_
    rf_cv_results = searches["rf"].cv_results_
    pd.DataFrame({
        "Trial_Iteration": np.arange(1, len(rf_cv_results["mean_test_score"]) + 1),
        "Train_Loss": -rf_cv_results["mean_train_score"],
        "Test_Loss": -rf_cv_results["mean_test_score"],
    }).to_csv(output_dir / f"loss_curve_rf_{series_name}.csv", index=False)

    # Save Feature Importance for XGBoost
    xgb_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': xgb_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    xgb_importance.to_csv(output_dir / f"feature_importance_xgb_{series_name}.csv", index=False)

    # Save Feature Importance for Random Forest
    rf_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    rf_importance.to_csv(output_dir / f"feature_importance_rf_{series_name}.csv", index=False)

    predictions = pd.DataFrame(index=test.index)
    predictions["y_bookings"] = y_test
    predictions["y_room_nights"] = test["y_room_nights"]
    predictions["pred_xgboost"] = xgb_model.predict(X_test)
    predictions["pred_rf"] = rf_model.predict(X_test)

    output_path = output_dir / f"preds_ml_{series_name}.csv"
    predictions.to_csv(output_path, index_label="Date")
    logging.info(
        "Saved %s (%s predictions; dropped %s incomplete training rows)",
        output_path,
        len(predictions),
        dropped_rows,
    )

    # Calculate metrics for this series
    metrics = []
    model_predictions = (
        ("XGBoost", xgb_baseline.predict(X_test), predictions["pred_xgboost"]),
        ("Random Forest", rf_baseline.predict(X_test), predictions["pred_rf"]),
    )
    for model_name, baseline_pred, tuned_pred in model_predictions:
        for tuning_status, y_pred in (("Default Baseline", baseline_pred), ("Tuned", tuned_pred)):
            metrics.append({
                "Hotel": series_name.capitalize(),
                "Model": model_name,
                "Tuning Status": tuning_status,
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "MASE": calculate_mase(y_test, y_pred, y_train),
            })

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("processed_data"),
                        help="Directory containing ts_<series>_features_{train,test}.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("processed_data"),
                        help="Directory for preds_ml_<series>.csv outputs")
    parser.add_argument("--series", nargs="+", default=None,
                        help="Series to train (default: all prepared hotel and room type series)")
    args = parser.parse_args()

    room_types_path = args.data_dir / "top_room_types.json"
    if room_types_path.is_file():
        top_room_types = json.loads(room_types_path.read_text(encoding="utf-8"))
        room_type_series = sorted(f"room_{room_type}" for room_type in top_room_types)
    else:
        room_type_series = sorted(
            path.name[len("ts_"):-len("_features_train.csv")]
            for path in args.data_dir.glob("ts_room_*_features_train.csv")
        )
    room_type_series = [
        series_name for series_name in room_type_series
        if (args.data_dir / f"ts_{series_name}_features_train.csv").is_file()
        and (args.data_dir / f"ts_{series_name}_features_test.csv").is_file()
    ]
    available_series = (*SERIES_NAMES, *room_type_series)
    selected_series = args.series or list(available_series)
    unknown_series = sorted(set(selected_series).difference(available_series))
    if unknown_series:
        parser.error(f"No prepared feature files found for series: {', '.join(unknown_series)}")

    all_metrics = []
    for series_name in selected_series:
        series_metrics = train_series(series_name, args.data_dir, args.out_dir)
        all_metrics.extend(series_metrics)

    if all_metrics:
        df_metrics = pd.DataFrame(all_metrics).round(2)
        print("\n--- Forecast Evaluation Metrics ---")
        print(df_metrics.to_string(index=False))
        
        metrics_path = args.out_dir / "evaluation_metrics.csv"
        df_metrics.to_csv(metrics_path, index=False)
        logging.info("Saved combined metrics table to %s", metrics_path)


if __name__ == "__main__":
    main()
