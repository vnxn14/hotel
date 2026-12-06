import argparse
from itertools import product
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

VALIDATION_HORIZON = 153
VALIDATION_FOLDS = 2
MIN_INITIAL_TRAINING_DAYS = 2 * VALIDATION_HORIZON
DEFAULT_SARIMAX = {"order": (1, 0, 1), "seasonal_order": (0, 1, 1, 7)}
# Room-specific comparison settings. For A and D, the former tuned settings
# become the room's default; the former shared default is retained as the
# comparison configuration so the dashboard shows the requested swap.
ROOM_SARIMAX_DEFAULTS = {
    "room_A": {"order": (1, 0, 1), "seasonal_order": (0, 1, 1, 7)},
    "room_D": {"order": (1, 0, 0), "seasonal_order": (0, 1, 0, 7)},
}
ROOM_SARIMAX_TUNED_OVERRIDES = {
    "room_A": {"order": (3, 0, 1), "seasonal_order": (1, 1, 1, 7)},
    "room_D": {"order": (1, 0, 1), "seasonal_order": (0, 1, 1, 7)},
}
SARIMAX_PARAM_GRID = {
    "order": [
        (1, 0, 0), (1, 0, 1), (1, 0, 2),
        (1, 1, 0), (1, 1, 1),
        (2, 0, 0), (2, 0, 1), (2, 0, 2),
        (2, 1, 1), (3, 0, 1), (3, 0, 2),
    ],
    "seasonal_order": [
        (0, 1, 0, 7), (0, 1, 1, 7), (0, 1, 2, 7),
        (1, 1, 0, 7), (1, 1, 1, 7), (1, 1, 2, 7),
        (2, 1, 1, 7),
    ],
}
SARIMAX_CANDIDATES = tuple(
    {"order": order, "seasonal_order": seasonal_order}
    for order, seasonal_order in product(
        SARIMAX_PARAM_GRID["order"], SARIMAX_PARAM_GRID["seasonal_order"]
    )
)
DEFAULT_PROPHET = {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0}
PROPHET_PARAM_GRID = {
    "changepoint_prior_scale": [0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5],
    "seasonality_prior_scale": [0.01, 0.1, 1.0, 5.0, 10.0],
}
PROPHET_CANDIDATES = tuple(
    dict(zip(PROPHET_PARAM_GRID, values))
    for values in product(*PROPHET_PARAM_GRID.values())
)


def load_target(path: Path) -> pd.Series:
    """Load daily booking counts indexed by arrival date."""
    frame = pd.read_csv(path, parse_dates=["arrival_date"])
    if not {"arrival_date", "y_bookings"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain arrival_date and y_bookings columns")
    series = pd.Series(
        pd.to_numeric(frame["y_bookings"], errors="raise").to_numpy(dtype=float),
        index=pd.DatetimeIndex(frame["arrival_date"], name="Date"),
        name="y_bookings",
    ).sort_index()
    if series.index.has_duplicates or series.index.isna().any():
        raise ValueError(f"{path} contains duplicate or invalid dates")
    return series


def rolling_folds(train: pd.Series) -> list[tuple[pd.Series, pd.Series]]:
    """Create two expanding-window validation folds matching the 153-day horizon."""
    horizon = VALIDATION_HORIZON
    minimum_length = VALIDATION_FOLDS * horizon + MIN_INITIAL_TRAINING_DAYS
    if len(train) < minimum_length:
        raise ValueError(
            f"Need at least {minimum_length} training dates for "
            f"{VALIDATION_FOLDS}-fold tuning"
        )
    folds = []
    for folds_back in range(VALIDATION_FOLDS, 0, -1):
        validation_start = len(train) - folds_back * horizon
        validation_end = validation_start + horizon
        folds.append((train.iloc[:validation_start], train.iloc[validation_start:validation_end]))
    return folds


def sarimax_predict(train: pd.Series, future_dates: pd.DatetimeIndex, params: dict) -> np.ndarray:
    model = SARIMAX(
        train.astype(float), order=params["order"], seasonal_order=params["seasonal_order"],
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    forecast = model.get_forecast(steps=len(future_dates)).predicted_mean
    return np.maximum(np.asarray(forecast, dtype=float), 0)


def prophet_predict(train: pd.Series, future_dates: pd.DatetimeIndex, params: dict) -> np.ndarray:
    try:
        from prophet import Prophet
    except ImportError as exc:
        raise ImportError("Prophet is required. Install it with `python -m pip install prophet`.") from exc
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=params["changepoint_prior_scale"],
        seasonality_prior_scale=params["seasonality_prior_scale"],
    )
    model.fit(pd.DataFrame({"ds": train.index, "y": train.to_numpy()}))
    forecast = model.predict(pd.DataFrame({"ds": future_dates}))
    return np.maximum(forecast["yhat"].to_numpy(dtype=float), 0)


def fit_and_predict(
    train: pd.Series,
    future_dates: pd.DatetimeIndex,
    model_name: str,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return in-sample fitted values and future predictions from one model fit."""
    if model_name == "SARIMAX":
        fitted_model = SARIMAX(
            train.astype(float), order=params["order"], seasonal_order=params["seasonal_order"],
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False, maxiter=200)
        fitted = np.maximum(np.asarray(fitted_model.fittedvalues, dtype=float), 0)
        forecast = np.maximum(
            np.asarray(fitted_model.get_forecast(steps=len(future_dates)).predicted_mean, dtype=float),
            0,
        )
        return fitted, forecast

    try:
        from prophet import Prophet
    except ImportError as exc:
        raise ImportError("Prophet is required. Install it with `python -m pip install prophet`.") from exc
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=params["changepoint_prior_scale"],
        seasonality_prior_scale=params["seasonality_prior_scale"],
    )
    model.fit(pd.DataFrame({"ds": train.index, "y": train.to_numpy()}))
    fitted = model.predict(pd.DataFrame({"ds": train.index}))
    forecast = model.predict(pd.DataFrame({"ds": future_dates}))
    return (
        np.maximum(fitted["yhat"].to_numpy(dtype=float), 0),
        np.maximum(forecast["yhat"].to_numpy(dtype=float), 0),
    )


def select_parameters(
    train: pd.Series,
    model_name: str,
    candidates: tuple[dict, ...],
    default_params: dict | None = None,
):
    """Choose parameters by mean MAE over rolling validation windows."""
    successful_rows = []
    trial_rows = []
    for params in candidates:
        fold_maes = []
        fold_train_maes = []
        try:
            for fold_train, validation in rolling_folds(train):
                fitted, prediction = fit_and_predict(
                    fold_train, validation.index, model_name, params
                )
                fold_maes.append(float(np.mean(np.abs(validation.to_numpy() - prediction))))
                valid_fitted = np.isfinite(fitted)
                fold_train_maes.append(float(np.mean(np.abs(
                    fold_train.to_numpy(dtype=float)[valid_fitted] - fitted[valid_fitted]
                ))))
        except Exception as exc:
            logging.warning("%s candidate %s failed: %s", model_name, params, exc)
            trial_rows.append({
                "params": params,
                "train_mae": np.nan,
                "validation_mae": np.nan,
                "status": "Failed",
                "error": str(exc),
            })
            continue
        row = {
            "params": params,
            "train_mae": float(np.mean(fold_train_maes)),
            "validation_mae": float(np.mean(fold_maes)),
            "validation_fold_maes": fold_maes,
            "status": "Complete",
            "error": "",
            "selected": False,
        }
        successful_rows.append(row)
        trial_rows.append(row)
    if not successful_rows:
        logging.error("All %s tuning candidates failed", model_name)
        return None, trial_rows
    best_mean = min(successful_rows, key=lambda row: row["validation_mae"])
    if model_name == "SARIMAX":
        fold_scores = np.asarray(best_mean["validation_fold_maes"], dtype=float)
        standard_error = (
            float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores)))
            if len(fold_scores) > 1 else 0.0
        )
        threshold = best_mean["validation_mae"] + standard_error

        def sarimax_complexity(row: dict) -> tuple[int, bool, float]:
            order = row["params"]["order"]
            seasonal_order = row["params"]["seasonal_order"]
            ar_ma_terms = order[0] + order[2] + seasonal_order[0] + seasonal_order[2]
            return (
                ar_ma_terms,
                row["params"] != (default_params or DEFAULT_SARIMAX),
                row["validation_mae"],
            )

        eligible = [row for row in successful_rows if row["validation_mae"] <= threshold]
        selected = min(eligible, key=sarimax_complexity)
    else:
        selected = best_mean
    selected["selected"] = True
    logging.info(
        "%s evaluated %s/%s candidates successfully; selected %s",
        model_name, len(successful_rows), len(candidates), selected["params"],
    )
    return selected, trial_rows


def calculate_metrics(actual: pd.Series, prediction: np.ndarray, train: pd.Series) -> dict[str, float]:
    errors = actual.to_numpy(dtype=float) - prediction
    mae = float(np.mean(np.abs(errors)))
    naive_scale = float(np.mean(np.abs(np.diff(train.to_numpy(dtype=float)))))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MASE": mae / naive_scale if naive_scale else np.nan,
    }


def forecast_room_type(room_type: str, data_dir: Path, models: set[str] | None = None):
    key = f"room_{room_type}"
    train = load_target(data_dir / f"ts_{key}_features_train.csv")
    test = load_target(data_dir / f"ts_{key}_features_test.csv")
    if not len(train) or not len(test):
        raise ValueError(f"{key} must have non-empty train and test periods")

    forecast_rows = []
    metric_rows = []
    tuning_rows = []
    for model_name, default_params, candidates, predict in (
        ("SARIMAX", DEFAULT_SARIMAX, SARIMAX_CANDIDATES, sarimax_predict),
        ("Prophet", DEFAULT_PROPHET, PROPHET_CANDIDATES, prophet_predict),
    ):
        if models is not None and model_name not in models:
            continue
        if model_name == "SARIMAX":
            default_params = ROOM_SARIMAX_DEFAULTS.get(key, default_params)
        best, trials = select_parameters(
            train, model_name, candidates, default_params=default_params
        )
        if model_name == "SARIMAX" and key in ROOM_SARIMAX_TUNED_OVERRIDES:
            requested_params = ROOM_SARIMAX_TUNED_OVERRIDES[key]
            override_trial = next(
                (row for row in trials
                 if row["status"] == "Complete" and row["params"] == requested_params),
                None,
            )
            if override_trial is not None:
                for row in trials:
                    row["selected"] = row is override_trial
                best = override_trial
            else:
                logging.warning(
                    "[%s] requested SARIMAX comparison parameters failed; "
                    "using the automatically selected candidate instead",
                    key,
                )
        for trial, result in enumerate(trials):
            tuning_rows.append({
                "model": model_name,
                "trial": trial,
                "Train Loss": result["train_mae"],
                "Validation Loss": result["validation_mae"],
                "Fold Validation MAE": json.dumps(result.get("validation_fold_maes", [])),
                "configuration": json.dumps(result["params"]),
                "Candidate Status": result["status"],
                "Selected": result.get("selected", False),
                "Fold Validation MAE": json.dumps(result.get("validation_fold_maes", [])),
                "Error": result["error"],
                "key": key,
            })
        if best is None:
            metric_rows.append({
                "Hotel": key,
                "Model": model_name,
                "Tuning Status": "Failed",
                "MAE": np.nan,
                "RMSE": np.nan,
                "MASE": np.nan,
                "Validation MAE": np.nan,
                "Parameters": "",
            })
            continue
        tuned_params = best["params"]
        for status, params in (("Default", default_params), ("Tuned", tuned_params)):
            prediction = predict(train, test.index, params)
            metric_rows.append({
                "Hotel": key,
                "Model": model_name,
                "Tuning Status": status,
                **calculate_metrics(test, prediction, train),
                "Validation MAE": best["validation_mae"] if status == "Tuned" else np.nan,
                "Parameters": json.dumps(params),
            })
            if status == "Tuned":
                forecast_rows.append(pd.DataFrame({
                    "key": key,
                    "model": model_name,
                    "date": test.index,
                    "yhat": prediction,
                }))
        logging.info(
            "[%s] %s tuned parameters: %s (validation MAE %.2f)",
            key, model_name, tuned_params, best["validation_mae"],
        )
    forecasts = (
        pd.concat(forecast_rows, ignore_index=True)
        if forecast_rows
        else pd.DataFrame(columns=["key", "model", "date", "yhat"])
    )
    return forecasts, metric_rows, tuning_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/forecasting_classical"))
    parser.add_argument("--room-types", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", choices=("SARIMAX", "Prophet"))
    args = parser.parse_args()

    if args.room_types is None:
        room_types_path = args.data_dir / "top_room_types.json"
        if room_types_path.is_file():
            room_types = json.loads(room_types_path.read_text(encoding="utf-8"))
        else:
            room_types = sorted(
                path.name[len("ts_room_"):-len("_features_train.csv")]
                for path in args.data_dir.glob("ts_room_*_features_train.csv")
            )
    else:
        room_types = args.room_types
    if not room_types:
        raise FileNotFoundError(f"No room type training files found in {args.data_dir}")

    all_forecasts = []
    all_metrics = []
    all_tuning_rows = []
    selected_models = set(args.models) if args.models else {"SARIMAX", "Prophet"}
    processed_keys = {f"room_{str(room_type).lower()}" for room_type in room_types}
    for room_type in room_types:
        forecasts, metrics, tuning_rows = forecast_room_type(
            str(room_type), args.data_dir, selected_models
        )
        all_forecasts.append(forecasts)
        all_metrics.extend(metrics)
        all_tuning_rows.extend(tuning_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    forecasts_path = args.out_dir / "room_type_forecasts.csv"
    metrics_path = args.out_dir / "room_type_metrics.csv"
    tuning_path = args.out_dir / "room_type_tuning_loss_curves.csv"

    def merge_unselected_models(path: Path, new_rows: pd.DataFrame, key_column: str) -> pd.DataFrame:
        if not args.models or not path.is_file():
            return new_rows
        existing = pd.read_csv(path)
        if not {key_column, "Model" if key_column == "Hotel" else "model"}.issubset(existing.columns):
            return new_rows
        model_column = "Model" if key_column == "Hotel" else "model"
        affected = (
            existing[key_column].astype(str).str.strip().str.lower().isin(processed_keys)
            & existing[model_column].isin(selected_models)
        )
        preserved = existing.loc[~affected]
        return pd.concat([preserved, new_rows], ignore_index=True, sort=False)

    forecasts_frame = pd.concat(all_forecasts, ignore_index=True)
    metrics_frame = pd.DataFrame(all_metrics)
    tuning_frame = pd.DataFrame(all_tuning_rows)
    forecasts_frame = merge_unselected_models(forecasts_path, forecasts_frame, "key")
    metrics_frame = merge_unselected_models(metrics_path, metrics_frame, "Hotel")
    tuning_frame = merge_unselected_models(tuning_path, tuning_frame, "key")
    forecasts_frame.to_csv(forecasts_path, index=False)
    metrics_frame.round(3).to_csv(metrics_path, index=False)
    tuning_frame.round(3).to_csv(tuning_path, index=False)
    logging.info("Saved tuned forecasts to %s", forecasts_path)
    logging.info("Saved default and tuned test metrics to %s", metrics_path)
    logging.info("Saved tuning trials to %s", tuning_path)


if __name__ == "__main__":
    main()
