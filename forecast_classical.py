import ast
import argparse
import itertools
import logging
import random
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

SERIES_NAMES = {"all": "All hotels", "city": "City Hotel", "resort": "Resort Hotel"}
WEEK = 7
DEFAULT_SARIMA_ORDER = (1, 0, 0)
DEFAULT_SEASONAL_ORDER = (0, 0, 0, 0)
DEFAULT_PROPHET_CHANGEPOINT_SCALE = 0.05
DEFAULT_PROPHET_SEASONALITY_SCALE = 10.0
DEFAULT_PROPHET_HOLIDAYS_SCALE = 10.0
SEARCH_SEED = 42
SARIMAX_SEARCH_ITERATIONS = 20
PROPHET_SEARCH_ITERATIONS = 20


BASE_SARIMA_ORDERS = ((1, 0, 1), (2, 0, 2), (1, 1, 1))
BASE_SEASONAL_ORDERS = ((1, 1, 1, WEEK), (0, 1, 1, WEEK))
SARIMA_ORDERS = (
    (1, 0, 0), (1, 0, 1), (1, 0, 2),
    (2, 0, 0), (2, 0, 1), (2, 0, 2),
    (1, 1, 0), (1, 1, 1), (2, 1, 1), (3, 0, 1),
)
SEASONAL_ORDERS = (
    (0, 0, 0, 0), (0, 1, 0, WEEK), (0, 1, 1, WEEK), (0, 1, 2, WEEK),
    (1, 1, 0, WEEK), (1, 1, 1, WEEK), (1, 1, 2, WEEK),
)
PROPHET_CHANGEPOINT_SCALES = (0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5)
PROPHET_SEASONALITY_SCALES = (0.01, 0.1, 1.0, 5.0, 10.0)
PROPHET_HOLIDAYS_SCALES = (0.1, 1.0, 5.0, 10.0)
PROPHET_CHANGEPOINT_RANGES = (0.8, 0.85, 0.9, 0.95)


def build_sarimax_candidates() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return the original six candidates plus reproducible random additions."""
    base = list(itertools.product(BASE_SARIMA_ORDERS, BASE_SEASONAL_ORDERS))
    default = (DEFAULT_SARIMA_ORDER, DEFAULT_SEASONAL_ORDER)
    population = [
        (order, seasonal_order)
        for order, seasonal_order in itertools.product(SARIMA_ORDERS, SEASONAL_ORDERS)
        if (order, seasonal_order) not in base and (order, seasonal_order) != default
    ]
    extra_count = min(SARIMAX_SEARCH_ITERATIONS - len(base), len(population))
    extra = random.Random(SEARCH_SEED).sample(population, max(0, extra_count))
    return base + extra


def build_prophet_candidates() -> list[dict[str, float | bool]]:
    """Return the original candidates plus reproducible joint parameter samples."""
    default = {
        "changepoint_prior_scale": DEFAULT_PROPHET_CHANGEPOINT_SCALE,
        "seasonality_prior_scale": DEFAULT_PROPHET_SEASONALITY_SCALE,
        "holidays_prior_scale": DEFAULT_PROPHET_HOLIDAYS_SCALE,
        "changepoint_range": 0.8,
        "yearly_seasonality": False,
    }
    base = [
        {**default, "changepoint_prior_scale": cp, "seasonality_prior_scale": sp}
        for cp, sp in ((0.001, 1.0), (0.005, 10.0), (0.01, 1.0),
                       (0.01, 10.0), (0.03, 10.0), (0.1, 10.0), (0.3, 10.0))
    ]
    base.extend([
        {**default, "holidays_prior_scale": hp}
        for hp in (0.1, 1.0, 5.0)
    ])
    base.extend([
        {**default, "changepoint_range": value}
        for value in (0.9, 0.95)
    ])

    def key(params: dict[str, float | bool]) -> tuple[float | bool, ...]:
        return tuple(params[name] for name in (
            "changepoint_prior_scale", "seasonality_prior_scale",
            "holidays_prior_scale", "changepoint_range", "yearly_seasonality",
        ))

    base_keys = {key(params) for params in base}
    base_keys.add(key(default))
    population = [
        {
            **default,
            "changepoint_prior_scale": cp,
            "seasonality_prior_scale": sp,
            "holidays_prior_scale": hp,
            "changepoint_range": change_range,
        }
        for cp, sp, hp, change_range in itertools.product(
            PROPHET_CHANGEPOINT_SCALES,
            PROPHET_SEASONALITY_SCALES,
            PROPHET_HOLIDAYS_SCALES,
            PROPHET_CHANGEPOINT_RANGES,
        )
    ]
    population = [params for params in population if key(params) not in base_keys]
    extra_count = min(PROPHET_SEARCH_ITERATIONS - len(base), len(population))
    extra = random.Random(SEARCH_SEED).sample(population, max(0, extra_count))
    return base + extra


# Data and evaluation
def load_series(
    data_dir: Path, key: str, test_ratio: float
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Load target and shared calendar/lag predictors, then split chronologically."""
    path = data_dir / f"forecasting_{key}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared forecasting file not found: {path}. Run prep_forecasting.py first.")

    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if "y_bookings" not in frame.columns:
        raise ValueError(f"{path} must contain the 'y_bookings' column")

    series = frame["y_bookings"].astype(float).sort_index()
    feature_columns = [column for column in frame if column.startswith("f_") or column == "time_idx"]
    if not feature_columns:
        raise ValueError(f"{path} does not contain the prepared calendar and lag features")
    features = frame[feature_columns].apply(pd.to_numeric, errors="raise").sort_index()
    if series.index.has_duplicates or series.index.isna().any():
        raise ValueError(f"{path} contains duplicate or invalid dates")
    series.index.name = "Date"
    if not series.index.equals(pd.date_range(series.index[0], series.index[-1], freq="D")):
        raise ValueError(f"{path} must contain one row for every calendar day")

    cutoff = int(len(series) * (1 - test_ratio))
    if cutoff <= 0 or cutoff >= len(series):
        raise ValueError("test_ratio must leave at least one date in both train and test sets")

    train, test = series.iloc[:cutoff], series.iloc[cutoff:]
    features_train, features_test = features.loc[train.index], features.loc[test.index]
    train.index.freq = test.index.freq = "D"
    return train, test, features_train, features_test


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series, train: pd.Series) -> dict[str, float]:
    """Calculate MAE, RMSE, and MASE scaled by previous-day naive training error."""
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    # Match train_ml_forecast.py: naive training forecast for each day is yesterday's value.
    scale = np.mean(np.abs(train.values[1:] - train.values[:-1]))
    mase = np.mean(np.abs(errors)) / scale if scale else np.nan
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MASE": float(mase),
    }


# Training-series diagnostics
def save_diagnostics(train: pd.Series, key: str, plot_dir: Path, log_lines: list[str]) -> None:
    """Save stationarity, autocorrelation, decomposition, and calendar plots."""
    adf_raw = adfuller(train)[1]
    adf_diff = adfuller(train.diff().dropna())[1]
    adf_weekly = adfuller(train.diff(WEEK).dropna())[1]
    log_lines.append(
        f"[{key}] ADF p-value: raw {adf_raw:.3f} | d=1 {adf_diff:.3f} | "
        f"seasonal diff (lag 7) {adf_weekly:.3f}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    plot_acf(train, lags=40, ax=axes[0, 0], title="ACF - raw")
    plot_pacf(train, lags=40, ax=axes[0, 1], title="PACF - raw", method="ywm")
    weekly_diff = train.diff(WEEK).dropna()
    plot_acf(weekly_diff, lags=40, ax=axes[1, 0], title="ACF - weekly difference")
    plot_pacf(weekly_diff, lags=40, ax=axes[1, 1], title="PACF - weekly difference", method="ywm")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{key}_acf_pacf.png", dpi=120)
    plt.close(fig)

    decomposition = STL(train, period=WEEK, robust=True).fit()
    fig = decomposition.plot()
    fig.set_size_inches(10, 7)
    fig.savefig(plot_dir / f"{key}_stl_weekly.png", dpi=120)
    plt.close(fig)

    weekday_means = train.groupby(train.index.dayofweek).mean()
    month_means = train.groupby(train.index.month).mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(np.arange(7), weekday_means.reindex(range(7)).values)
    axes[0].set_xticks(np.arange(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[0].set_title("Average bookings by weekday")
    axes[1].bar(month_means.index, month_means.values)
    axes[1].set_title("Average bookings by month (training period)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{key}_seasonality.png", dpi=120)
    plt.close(fig)


# Forecast models
def _sarimax_walk_forward(
    train: pd.Series,
    validation: pd.Series,
    exog_train: pd.DataFrame,
    exog_validation: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fit on train, predict validation one day at a time, and append each actual."""
    if feature_columns is not None:
        exog_train = exog_train[feature_columns]
        exog_validation = exog_validation[feature_columns]
    result = SARIMAX(
        train, exog=exog_train, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    train_predictions = np.asarray(result.fittedvalues, dtype=float)
    train_mae = float(np.mean(np.abs(train.values - np.maximum(train_predictions, 0))))
    predictions = []
    for date, actual in validation.items():
        one_step = result.get_forecast(steps=1, exog=exog_validation.loc[[date]])
        predictions.append(float(one_step.predicted_mean.iloc[0]))
        observation = pd.Series([actual], index=[date], name=train.name)
        result = result.append(observation, exog=exog_validation.loc[[date]], refit=False)
    return np.asarray(predictions), float(result.aic), train_mae


def tune_sarimax(train: pd.Series, features: pd.DataFrame, key: str, log_lines: list[str]):
    """Select SARIMAX orders and score the fixed default and tuned setups."""
    validation_days = 14
    if len(train) <= validation_days * 2 + 100:
        raise ValueError("Not enough training history for SARIMAX tuning folds")
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]

    def score_configuration(order, seasonal_order):
        fold_metrics = []
        fold_aic = []
        fold_train_mae = []
        for fold_train, validation in folds:
            prediction, aic, train_mae = _sarimax_walk_forward(
                fold_train, validation,
                features.loc[fold_train.index], features.loc[validation.index],
                order, seasonal_order,
            )
            prediction_series = pd.Series(
                np.maximum(prediction, 0), index=validation.index, name=validation.name
            )
            fold_metrics.append(calculate_metrics(validation, prediction_series, fold_train))
            fold_aic.append(aic)
            fold_train_mae.append(train_mae)
        mean_metrics = {
            metric: float(np.mean([fold[metric] for fold in fold_metrics]))
            for metric in ("MAE", "RMSE", "MASE")
        }
        return float(np.mean(fold_train_mae)), mean_metrics, float(np.mean(fold_aic))

    default_train_mae, default_metrics, _ = score_configuration(
        DEFAULT_SARIMA_ORDER, DEFAULT_SEASONAL_ORDER
    )
    default_mae = default_metrics["MAE"]
    loss_rows = [{
        "model": "SARIMAX", "trial": 0, "Train Loss": default_train_mae,
        "Validation Loss": default_mae, "configuration": "Default parameter configuration",
    }]
    scores = []
    candidates = build_sarimax_candidates()
    for trial, (order, seasonal_order) in enumerate(candidates, start=1):
        try:
            mean_train_mae, validation_metrics, mean_aic = score_configuration(order, seasonal_order)
            mean_validation_mae = validation_metrics["MAE"]
            scores.append((validation_metrics, mean_train_mae, mean_aic, order, seasonal_order))
            loss_rows.append({
                "model": "SARIMAX", "trial": trial, "Train Loss": mean_train_mae,
                "Validation Loss": mean_validation_mae,
                "configuration": f"order={order}, seasonal_order={seasonal_order}",
            })
        except Exception as exc:
            logging.warning("Tuning SARIMAX %s x %s failed for %s: %s", order, seasonal_order, key, exc)
    if not scores:
        raise RuntimeError(f"All SARIMAX validation candidates failed for '{key}'")
    scores.sort(key=lambda row: row[0]["MAE"])
    best_metrics, _, best_aic, order, seasonal_order = scores[0]
    best_mae = best_metrics["MAE"]
    log_lines.append(
        f"[{key}] SARIMAX evaluated {len(scores)}/{len(candidates)} candidates using "
        f"2x14-day walk-forward MAE; selected {order} x {seasonal_order}; "
        f"validation MAE {best_mae:.2f} (default CV MAE {default_mae:.2f}); mean AIC {best_aic:.1f}"
    )
    return order, seasonal_order, default_metrics, best_metrics, loss_rows


def sarimax_feature_importance(
    train: pd.Series,
    features: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> pd.DataFrame:
    """Measure validation-MAE increase after removing each shared predictor."""
    validation_days = 14
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]
    feature_names = list(features.columns)
    baseline_maes = []
    for fold_train, validation in folds:
        prediction, _, _ = _sarimax_walk_forward(
            fold_train, validation,
            features.loc[fold_train.index], features.loc[validation.index],
            order, seasonal_order,
        )
        baseline_maes.append(float(np.mean(np.abs(validation.values - np.maximum(prediction, 0)))) )

    rows = []
    for feature in feature_names:
        ablated_maes = []
        retained = [name for name in feature_names if name != feature]
        for fold_train, validation in folds:
            prediction, _, _ = _sarimax_walk_forward(
                fold_train, validation,
                features.loc[fold_train.index], features.loc[validation.index],
                order, seasonal_order, feature_columns=retained,
            )
            ablated_maes.append(float(np.mean(np.abs(validation.values - np.maximum(prediction, 0)))) )
        rows.append({"Feature": feature, "Importance": float(np.mean(ablated_maes) - np.mean(baseline_maes))})
    return pd.DataFrame(rows).sort_values("Importance", ascending=False)


def fit_sarimax(
    train: pd.Series,
    test: pd.Series,
    features_train: pd.DataFrame,
    features_test: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    key: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Fit selected orders on all training dates and update one day at a time."""
    result = SARIMAX(
        train, exog=features_train, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    confidence = result.conf_int()
    coefficient_rows = []
    for name, value in result.params.items():
        if name in features_train.columns:
            coefficient_rows.append({
                "term": name,
                "coefficient": float(value),
                "lower": float(confidence.loc[name].iloc[0]),
                "upper": float(confidence.loc[name].iloc[1]),
            })
    pd.DataFrame(coefficient_rows).to_csv(output_dir / f"sarimax_coefficients_{key}.csv", index=False)
    forecasts = []
    for date, actual in test.items():
        one_step = result.get_forecast(steps=1, exog=features_test.loc[[date]])
        interval = one_step.conf_int(alpha=0.05).iloc[0]
        forecasts.append((float(one_step.predicted_mean.iloc[0]), float(interval.iloc[0]), float(interval.iloc[1])))
        new_observation = pd.Series([actual], index=[date], name=train.name)
        result = result.append(new_observation, exog=features_test.loc[[date]], refit=False)
    return pd.DataFrame(forecasts, columns=["yhat", "lower", "upper"], index=test.index)


def fit_prophet(
    train: pd.Series,
    test: pd.Series,
    features_train: pd.DataFrame,
    features_test: pd.DataFrame,
    holidays: str,
    changepoint_prior_scale: float = 0.05,
    seasonality_prior_scale: float = 10.0,
    holidays_prior_scale: float = 10.0,
    changepoint_range: float = 0.8,
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = False,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Update Prophet with each observed test day before predicting the next day."""
    try:
        from prophet import Prophet
    except ImportError as exc:
        raise ImportError("Prophet is required. Install it with `python -m pip install prophet`.") from exc

    if feature_columns is not None:
        features_train = features_train[feature_columns]
        features_test = features_test[feature_columns]
    training_frame = pd.DataFrame({"ds": train.index, "y": train.values})
    training_frame = pd.concat([training_frame, features_train.reset_index(drop=True)], axis=1)
    def make_model():
        model = Prophet(
            interval_width=0.95,
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=False,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_prior_scale=seasonality_prior_scale,
            holidays_prior_scale=holidays_prior_scale,
            changepoint_range=changepoint_range,
        )
        if holidays:
            model.add_country_holidays(country_name=holidays)
        for feature in features_train.columns:
            model.add_regressor(feature)
        return model

    model = make_model()
    model.fit(training_frame)
    fitted_training = model.predict(training_frame[["ds", *features_train.columns]])
    train_mae = float(np.mean(np.abs(train.values - np.maximum(fitted_training["yhat"].values, 0))))
    rows = []
    history = training_frame.copy()
    for date, test_value in test.items():
        prediction_frame = pd.DataFrame({"ds": [date]})
        prediction_frame = pd.concat(
            [prediction_frame, features_test.loc[[date]].reset_index(drop=True)], axis=1
        )
        forecast = model.predict(prediction_frame).iloc[0]
        rows.append((forecast["yhat"], forecast["yhat_lower"], forecast["yhat_upper"],
                     forecast["trend"], forecast.get("weekly", 0.0), forecast.get("holidays", 0.0)))
        new_row = pd.DataFrame({"ds": [date], "y": [test_value]})
        new_row = pd.concat([new_row, features_test.loc[[date]].reset_index(drop=True)], axis=1)
        history = pd.concat([history, new_row], ignore_index=True)
        model = make_model()
        model.fit(history)
    forecast_frame = pd.DataFrame(
        rows, columns=["yhat", "lower", "upper", "trend", "weekly", "holidays"], index=test.index
    )
    forecast_frame.attrs["train_mae"] = train_mae
    return forecast_frame


def tune_prophet(
    train: pd.Series, features: pd.DataFrame, key: str, holidays: str, log_lines: list[str]
):
    """Select Prophet priors and score default and tuned setups on expanding folds."""
    validation_days = 7
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]

    def score_configuration(configuration):
        fold_metrics = []
        fold_train_mae = []
        for fold_train, validation in folds:
            prediction = fit_prophet(
                fold_train, validation,
                features.loc[fold_train.index], features.loc[validation.index], holidays,
                changepoint_prior_scale=configuration["changepoint_prior_scale"],
                seasonality_prior_scale=configuration["seasonality_prior_scale"],
                holidays_prior_scale=configuration["holidays_prior_scale"],
                changepoint_range=configuration["changepoint_range"],
                yearly_seasonality=configuration["yearly_seasonality"],
            )
            prediction_series = pd.Series(
                np.maximum(prediction["yhat"].values, 0),
                index=validation.index,
                name=validation.name,
            )
            fold_metrics.append(calculate_metrics(validation, prediction_series, fold_train))
            fold_train_mae.append(float(prediction.attrs["train_mae"]))
        mean_metrics = {
            metric: float(np.mean([fold[metric] for fold in fold_metrics]))
            for metric in ("MAE", "RMSE", "MASE")
        }
        return float(np.mean(fold_train_mae)), mean_metrics

    default_configuration = {
        "changepoint_prior_scale": DEFAULT_PROPHET_CHANGEPOINT_SCALE,
        "seasonality_prior_scale": DEFAULT_PROPHET_SEASONALITY_SCALE,
        "holidays_prior_scale": DEFAULT_PROPHET_HOLIDAYS_SCALE,
        "changepoint_range": 0.8,
        "yearly_seasonality": False,
    }
    default_train_mae, default_metrics = score_configuration(default_configuration)
    default_mae = default_metrics["MAE"]
    loss_rows = [{
        "model": "Prophet", "trial": 0, "Train Loss": default_train_mae,
        "Validation Loss": default_mae, "configuration": "Default parameter configuration",
    }]

    candidates = build_prophet_candidates()
    scores = []
    for trial, configuration in enumerate(candidates, start=1):
        try:
            train_mae, validation_metrics = score_configuration(configuration)
            validation_mae = validation_metrics["MAE"]
            scores.append((validation_metrics, train_mae, configuration))
            loss_rows.append({
                "model": "Prophet", "trial": trial, "Train Loss": train_mae,
                "Validation Loss": validation_mae,
                "configuration": (
                    ", ".join(f"{name}={value}" for name, value in configuration.items())
                ),
            })
        except Exception as exc:
            logging.warning("Prophet tuning candidate failed for %s: %s", key, exc)
    if not scores:
        raise RuntimeError(f"All Prophet validation candidates failed for '{key}'")
    best_metrics, _, best_configuration = min(scores, key=lambda score: score[0]["MAE"])
    validation_mae = best_metrics["MAE"]
    log_lines.append(
        f"[{key}] Prophet evaluated {len(scores)}/{len(candidates)} candidates using "
        f"2x7-day walk-forward MAE; "
        f"{best_configuration}; validation MAE {validation_mae:.2f} "
        f"(default CV MAE {default_mae:.2f})"
    )
    return best_configuration, default_metrics, best_metrics, loss_rows


def prophet_feature_importance(
    train: pd.Series,
    features: pd.DataFrame,
    holidays: str,
    changepoint_scale: float,
    seasonality_scale: float,
    holidays_scale: float = DEFAULT_PROPHET_HOLIDAYS_SCALE,
    changepoint_range: float = 0.8,
    yearly_seasonality: bool = False,
) -> pd.DataFrame:
    """Measure validation-MAE increase after removing each shared predictor."""
    validation_days = 7
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]
    baseline_maes = []
    for fold_train, validation in folds:
        baseline = fit_prophet(
            fold_train, validation,
            features.loc[fold_train.index], features.loc[validation.index], holidays,
            changepoint_prior_scale=changepoint_scale,
            seasonality_prior_scale=seasonality_scale,
            holidays_prior_scale=holidays_scale,
            changepoint_range=changepoint_range,
            yearly_seasonality=yearly_seasonality,
        )
        baseline_maes.append(float(np.mean(np.abs(
            validation.values - np.maximum(baseline["yhat"].values, 0)
        ))))

    rows = []
    for feature in features.columns:
        ablated_maes = []
        retained = [name for name in features.columns if name != feature]
        for fold_train, validation in folds:
            ablated = fit_prophet(
                fold_train, validation,
                features.loc[fold_train.index], features.loc[validation.index], holidays,
                changepoint_prior_scale=changepoint_scale,
                seasonality_prior_scale=seasonality_scale,
                holidays_prior_scale=holidays_scale,
                changepoint_range=changepoint_range,
                yearly_seasonality=yearly_seasonality,
                feature_columns=retained,
            )
            ablated_maes.append(float(np.mean(np.abs(
                validation.values - np.maximum(ablated["yhat"].values, 0)
            ))))
        rows.append({"Feature": feature, "Importance": float(np.mean(ablated_maes) - np.mean(baseline_maes))})
    return pd.DataFrame(rows).sort_values("Importance", ascending=False)


# Run and save one series
def run_series(
    key: str,
    data_dir: Path,
    output_dir: Path,
    test_ratio: float,
    holidays: str,
    log_lines: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit all models for one hotel series and save its forecast plot."""
    train, test, features_train, features_test = load_series(data_dir, key, test_ratio)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "[%s] train %s days (%s to %s), test %s days (from %s)",
        key, len(train), train.index[0].date(), train.index[-1].date(), len(test), test.index[0].date(),
    )
    save_diagnostics(train, key, plot_dir, log_lines)
    (
        sarima_order,
        seasonal_order,
        sarimax_default_metrics,
        sarimax_tuned_metrics,
        sarimax_loss_rows,
    ) = tune_sarimax(train, features_train, key, log_lines)
    sarimax_feature_importance(train, features_train, sarima_order, seasonal_order).assign(
        Method="Validation MAE increase"
    ).to_csv(output_dir / f"sarimax_importance_{key}.csv", index=False)
    (
        prophet_configuration,
        prophet_default_metrics,
        prophet_tuned_metrics,
        prophet_loss_rows,
    ) = tune_prophet(
        train, features_train, key, holidays, log_lines
    )
    prophet_feature_importance(
        train, features_train, holidays,
        prophet_configuration["changepoint_prior_scale"],
        prophet_configuration["seasonality_prior_scale"],
        prophet_configuration["holidays_prior_scale"],
        prophet_configuration["changepoint_range"],
        prophet_configuration["yearly_seasonality"],
    ).assign(Method="Validation MAE increase").to_csv(
        output_dir / f"prophet_importance_{key}.csv", index=False
    )

    tuning_comparison = pd.DataFrame([
        {
            "key": key, "model": "SARIMAX", "status": "Default",
            **sarimax_default_metrics,
            "configuration": (
                f"order={DEFAULT_SARIMA_ORDER}, seasonal_order={DEFAULT_SEASONAL_ORDER}"
            ),
        },
        {
            "key": key, "model": "SARIMAX", "status": "Tuned",
            **sarimax_tuned_metrics,
            "configuration": f"order={sarima_order}, seasonal_order={seasonal_order}",
        },
        {
            "key": key, "model": "Prophet", "status": "Default",
            **prophet_default_metrics,
            "configuration": (
                f"changepoint_prior_scale={DEFAULT_PROPHET_CHANGEPOINT_SCALE}, "
                f"seasonality_prior_scale={DEFAULT_PROPHET_SEASONALITY_SCALE}"
            ),
        },
        {
            "key": key, "model": "Prophet", "status": "Tuned",
            **prophet_tuned_metrics,
            "configuration": str(prophet_configuration),
        },
    ])
    tuning_loss_curves = pd.DataFrame(
        sarimax_loss_rows + prophet_loss_rows
    ).assign(key=key)

    forecasts = {
        "SARIMAX": fit_sarimax(
            train, test, features_train, features_test, sarima_order, seasonal_order, key, output_dir
        ),
        "Prophet": fit_prophet(
            train, test, features_train, features_test, holidays,
            **prophet_configuration,
        ),
    }

    metric_rows = []
    forecast_frames = []
    for model_name, prediction in forecasts.items():
        prediction["yhat"] = prediction["yhat"].clip(lower=0)
        metric_rows.append({
            "key": key,
            "model": model_name,
            **calculate_metrics(test, prediction["yhat"], train),
        })
        forecast_frames.append(pd.DataFrame({
            "key": key,
            "model": model_name,
            "date": test.index,
            "y_true": test.values,
            "yhat": prediction["yhat"].values,
            "lower": prediction["lower"] if "lower" in prediction else np.nan,
            "upper": prediction["upper"] if "upper" in prediction else np.nan,
        }))
        logging.info(
            "[%s] %-26s MAE %.1f  RMSE %.1f  MASE %.2f",
            key, model_name, metric_rows[-1]["MAE"], metric_rows[-1]["RMSE"], metric_rows[-1]["MASE"],
        )

    _save_forecast_plot(train, test, forecasts, key, plot_dir)
    return (
        pd.DataFrame(metric_rows),
        pd.concat(forecast_frames, ignore_index=True),
        tuning_comparison,
        tuning_loss_curves,
    )


def _save_forecast_plot(
    train: pd.Series,
    test: pd.Series,
    forecasts: dict[str, pd.DataFrame],
    key: str,
    plot_dir: Path,
) -> None:
    """Plot recent training history, test actuals, and model forecasts."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(train.index[-120:], train.values[-120:], color="grey", label="Train (history)")
    ax.plot(test.index, test.values, color="black", label="Actual (test)")
    for model_name, prediction in forecasts.items():
        ax.plot(test.index, prediction["yhat"], label=model_name, linewidth=1.2)

    prophet_forecast = forecasts["Prophet"]
    ax.fill_between(
        test.index,
        prophet_forecast["lower"].clip(lower=0),
        prophet_forecast["upper"],
        alpha=0.12,
        label="Prophet 95%",
    )
    ax.set_title(f"Daily booking demand - {SERIES_NAMES[key]}")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{key}_forecast.png", dpi=120)
    plt.close(fig)


def refresh_tuning_comparison_metrics(
    data_dir: Path,
    output_dir: Path,
    test_ratio: float,
    holidays: str,
    keys: list[str],
) -> None:
    """Recalculate saved classical default/tuned validation metrics without retuning."""
    comparison_path = output_dir / "tuning_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(
            f"{comparison_path} is missing. Run forecast_classical.py first to save tuned configurations."
        )
    comparison = pd.read_csv(comparison_path)
    required_columns = {"key", "model", "status", "configuration", "MAE"}
    if not required_columns.issubset(comparison.columns):
        raise ValueError(f"{comparison_path} does not contain the saved default/tuned configurations")

    for key in keys:
        train, _, features_train, _ = load_series(data_dir, key, test_ratio)
        for model_name, validation_days in (("SARIMAX", 14), ("Prophet", 7)):
            folds = [
                (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
                (train.iloc[:-validation_days], train.iloc[-validation_days:]),
            ]
            rows = comparison[
                (comparison["key"] == key) & (comparison["model"] == model_name)
            ]
            for index, row in rows.iterrows():
                if row["status"] == "Default":
                    if model_name == "SARIMAX":
                        order, seasonal_order = DEFAULT_SARIMA_ORDER, DEFAULT_SEASONAL_ORDER
                    else:
                        configuration = {
                            "changepoint_prior_scale": DEFAULT_PROPHET_CHANGEPOINT_SCALE,
                            "seasonality_prior_scale": DEFAULT_PROPHET_SEASONALITY_SCALE,
                            "holidays_prior_scale": DEFAULT_PROPHET_HOLIDAYS_SCALE,
                            "changepoint_range": 0.8,
                            "yearly_seasonality": False,
                        }
                elif model_name == "SARIMAX":
                    order_text, seasonal_text = str(row["configuration"]).split(
                        ", seasonal_order=", 1
                    )
                    order = ast.literal_eval(order_text.removeprefix("order="))
                    seasonal_order = ast.literal_eval(seasonal_text)
                else:
                    configuration = ast.literal_eval(str(row["configuration"]))

                fold_metrics = []
                for fold_train, validation in folds:
                    if model_name == "SARIMAX":
                        prediction, _, _ = _sarimax_walk_forward(
                            fold_train,
                            validation,
                            features_train.loc[fold_train.index],
                            features_train.loc[validation.index],
                            order,
                            seasonal_order,
                        )
                        prediction_values = np.maximum(prediction, 0)
                    else:
                        prediction = fit_prophet(
                            fold_train,
                            validation,
                            features_train.loc[fold_train.index],
                            features_train.loc[validation.index],
                            holidays,
                            changepoint_prior_scale=configuration["changepoint_prior_scale"],
                            seasonality_prior_scale=configuration["seasonality_prior_scale"],
                            holidays_prior_scale=configuration["holidays_prior_scale"],
                            changepoint_range=configuration["changepoint_range"],
                            yearly_seasonality=configuration["yearly_seasonality"],
                        )
                        prediction_values = np.maximum(prediction["yhat"].values, 0)
                    prediction_series = pd.Series(
                        prediction_values, index=validation.index, name=validation.name
                    )
                    fold_metrics.append(
                        calculate_metrics(validation, prediction_series, fold_train)
                    )

                for metric in ("MAE", "RMSE", "MASE"):
                    comparison.loc[index, metric] = float(
                        np.mean([fold[metric] for fold in fold_metrics])
                    )
        logging.info("[%s] refreshed SARIMAX and Prophet default/tuned validation metrics", key)

    comparison.round(3).to_csv(comparison_path, index=False)
    logging.info("Updated classical tuning metrics in '%s'", comparison_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("processed_data"),
                        help="Directory containing forecasting_<key>.csv files")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/forecasting_classical"),
                        help="Directory for metrics, forecasts, diagnostics, and plots")
    parser.add_argument("--keys", nargs="+", choices=SERIES_NAMES, default=list(SERIES_NAMES),
                        help="Series to forecast (default: all city resort)")
    parser.add_argument("--test-ratio", type=float, default=0.20,
                        help="Fraction of latest dates reserved for testing")
    parser.add_argument("--holidays", default="PT",
                        help="Prophet country code for holidays; pass an empty string to disable")
    parser.add_argument("--refresh-tuning-metrics-only", action="store_true",
                        help="Recalculate saved SARIMAX and Prophet default/tuned validation metrics without retuning")
    args = parser.parse_args()

    if args.refresh_tuning_metrics_only:
        refresh_tuning_comparison_metrics(
            args.data_dir, args.out_dir, args.test_ratio, args.holidays, args.keys
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []
    all_metrics = []
    all_forecasts = []
    all_tuning_comparisons = []
    all_tuning_loss_curves = []
    for key in args.keys:
        metrics, forecasts, tuning_comparison, tuning_loss_curves = run_series(
            key, args.data_dir, args.out_dir, args.test_ratio, args.holidays, log_lines
        )
        all_metrics.append(metrics)
        all_forecasts.append(forecasts)
        all_tuning_comparisons.append(tuning_comparison)
        all_tuning_loss_curves.append(tuning_loss_curves)

    metrics_path = args.out_dir / "metrics.csv"
    forecasts_path = args.out_dir / "forecasts.csv"
    diagnostics_path = args.out_dir / "diagnostics.txt"
    tuning_comparison_path = args.out_dir / "tuning_comparison.csv"
    tuning_loss_curves_path = args.out_dir / "tuning_loss_curves.csv"
    pd.concat(all_metrics, ignore_index=True).round(3).to_csv(metrics_path, index=False)
    pd.concat(all_forecasts, ignore_index=True).to_csv(forecasts_path, index=False)
    pd.concat(all_tuning_comparisons, ignore_index=True).round(3).to_csv(
        tuning_comparison_path, index=False
    )
    pd.concat(all_tuning_loss_curves, ignore_index=True).round(3).to_csv(
        tuning_loss_curves_path, index=False
    )
    diagnostics_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    logging.info(
        "Saved metrics.csv, forecasts.csv, tuning_comparison.csv, tuning_loss_curves.csv, "
        "diagnostics.txt, and plots/ in '%s'",
        args.out_dir,
    )


if __name__ == "__main__":
    main()
