"""Tune and evaluate SARIMAX and Prophet room type forecasts.

The final test period is held out from tuning. Candidate settings are selected
using two 14-day rolling validation windows inside the training history.
Outputs are written to ``outputs/forecasting_classical``.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

VALIDATION_HORIZON = 14
DEFAULT_SARIMAX = {"order": (1, 0, 1), "seasonal_order": (0, 1, 1, 7)}
SARIMAX_CANDIDATES = (
    DEFAULT_SARIMAX,
    {"order": (1, 0, 0), "seasonal_order": (0, 1, 1, 7)},
    {"order": (2, 0, 1), "seasonal_order": (1, 1, 1, 7)},
    {"order": (1, 1, 1), "seasonal_order": (0, 1, 1, 7)},
)
DEFAULT_PROPHET = {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0}
PROPHET_CANDIDATES = (
    DEFAULT_PROPHET,
    {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 1.0},
    {"changepoint_prior_scale": 0.3, "seasonality_prior_scale": 1.0},
    {"changepoint_prior_scale": 0.3, "seasonality_prior_scale": 10.0},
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
    """Create two expanding-window validation folds, each 14 days long."""
    horizon = VALIDATION_HORIZON
    if len(train) <= 2 * horizon:
        raise ValueError(f"Need more than {2 * horizon} training dates for tuning")
    return [
        (train.iloc[:-2 * horizon], train.iloc[-2 * horizon:-horizon]),
        (train.iloc[:-horizon], train.iloc[-horizon:]),
    ]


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


def select_parameters(train: pd.Series, model_name: str, candidates: tuple[dict, ...]):
    """Choose parameters by mean MAE over the rolling validation windows."""
    predict = sarimax_predict if model_name == "SARIMAX" else prophet_predict
    rows = []
    for params in candidates:
        fold_maes = []
        try:
            for fold_train, validation in rolling_folds(train):
                prediction = predict(fold_train, validation.index, params)
                fold_maes.append(float(np.mean(np.abs(validation.to_numpy() - prediction))))
        except Exception as exc:
            logging.warning("%s candidate %s failed: %s", model_name, params, exc)
            continue
        rows.append({"params": params, "validation_mae": float(np.mean(fold_maes))})
    if not rows:
        raise RuntimeError(f"All {model_name} tuning candidates failed")
    return min(rows, key=lambda row: row["validation_mae"]), rows


def calculate_metrics(actual: pd.Series, prediction: np.ndarray, train: pd.Series) -> dict[str, float]:
    errors = actual.to_numpy(dtype=float) - prediction
    mae = float(np.mean(np.abs(errors)))
    naive_scale = float(np.mean(np.abs(np.diff(train.to_numpy(dtype=float)))))
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MASE": mae / naive_scale if naive_scale else np.nan,
    }


def forecast_room_type(room_type: str, data_dir: Path):
    key = f"room_{room_type}"
    train = load_target(data_dir / f"ts_{key}_features_train.csv")
    test = load_target(data_dir / f"ts_{key}_features_test.csv")
    if not len(train) or not len(test):
        raise ValueError(f"{key} must have non-empty train and test periods")

    forecast_rows = []
    metric_rows = []
    for model_name, default_params, candidates, predict in (
        ("SARIMAX", DEFAULT_SARIMAX, SARIMAX_CANDIDATES, sarimax_predict),
        ("Prophet", DEFAULT_PROPHET, PROPHET_CANDIDATES, prophet_predict),
    ):
        best, _ = select_parameters(train, model_name, candidates)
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
    return pd.concat(forecast_rows, ignore_index=True), metric_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/forecasting_classical"))
    parser.add_argument("--room-types", nargs="+", default=None)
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
    for room_type in room_types:
        forecasts, metrics = forecast_room_type(str(room_type), args.data_dir)
        all_forecasts.append(forecasts)
        all_metrics.extend(metrics)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    forecasts_path = args.out_dir / "room_type_forecasts.csv"
    metrics_path = args.out_dir / "room_type_metrics.csv"
    pd.concat(all_forecasts, ignore_index=True).to_csv(forecasts_path, index=False)
    pd.DataFrame(all_metrics).round(3).to_csv(metrics_path, index=False)
    logging.info("Saved tuned forecasts to %s", forecasts_path)
    logging.info("Saved default and tuned test metrics to %s", metrics_path)


if __name__ == "__main__":
    main()
