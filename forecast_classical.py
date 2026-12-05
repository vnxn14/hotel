"""Forecast daily hotel bookings with classical time-series models.

Input files are created by ``prep_forecasting.py``:
    processed_data/forecasting_{city,all,resort}.csv

Outputs:
    forecasts.csv       Actual values and predictions for each test date
    metrics.csv         MAE, RMSE, and previous-day naive MASE
    diagnostics.txt     Training-series diagnostics and selected SARIMAX orders
    plots/              Diagnostics and forecast comparison plots

The last ``test_ratio`` of dates is held out. Forecasts are made one day at a
time; after each prediction, that day's actual value is added to the history
before forecasting the next day.
"""
import argparse
import itertools
import logging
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
SARIMA_ORDERS = ((1, 0, 1), (2, 0, 2), (1, 1, 1))
SEASONAL_ORDERS = ((1, 1, 1, WEEK), (0, 1, 1, WEEK))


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
def seasonal_naive(train: pd.Series, test: pd.Series, period: int) -> pd.DataFrame:
    """Forecast each day from the actual observation one season earlier."""
    history = train.copy()
    forecasts = []
    for date, actual in test.items():
        source_date = date - pd.Timedelta(days=period)
        forecasts.append(history.loc[source_date])
        history.loc[date] = actual
    return pd.DataFrame({"yhat": forecasts}, index=test.index)


def _sarimax_walk_forward(
    train: pd.Series,
    validation: pd.Series,
    exog_train: pd.DataFrame,
    exog_validation: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Fit on train, predict validation one day at a time, and append each actual."""
    if feature_columns is not None:
        exog_train = exog_train[feature_columns]
        exog_validation = exog_validation[feature_columns]
    result = SARIMAX(
        train, exog=exog_train, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    predictions = []
    for date, actual in validation.items():
        one_step = result.get_forecast(steps=1, exog=exog_validation.loc[[date]])
        predictions.append(float(one_step.predicted_mean.iloc[0]))
        observation = pd.Series([actual], index=[date], name=train.name)
        result = result.append(observation, exog=exog_validation.loc[[date]], refit=False)
    return np.asarray(predictions), float(result.aic)


def tune_sarimax(train: pd.Series, features: pd.DataFrame, key: str, log_lines: list[str]):
    """Select SARIMAX orders by two expanding-window validation folds (MAE)."""
    validation_days = 14
    if len(train) <= validation_days * 2 + 100:
        raise ValueError("Not enough training history for SARIMAX tuning folds")
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]
    scores = []
    for order, seasonal_order in itertools.product(SARIMA_ORDERS, SEASONAL_ORDERS):
        fold_mae = []
        fold_aic = []
        try:
            for fold_train, validation in folds:
                prediction, aic = _sarimax_walk_forward(
                    fold_train, validation,
                    features.loc[fold_train.index], features.loc[validation.index],
                    order, seasonal_order,
                )
                fold_mae.append(float(np.mean(np.abs(validation.values - np.maximum(prediction, 0)))))
                fold_aic.append(aic)
            scores.append((np.mean(fold_mae), np.mean(fold_aic), order, seasonal_order))
        except Exception as exc:
            logging.warning("Tuning SARIMAX %s x %s failed for %s: %s", order, seasonal_order, key, exc)
    if not scores:
        raise RuntimeError(f"All SARIMAX validation candidates failed for '{key}'")
    scores.sort(key=lambda row: row[0])
    best_mae, best_aic, order, seasonal_order = scores[0]
    log_lines.append(
        f"[{key}] SARIMAX tuned by 2x14-day walk-forward MAE: {order} x {seasonal_order}; "
        f"validation MAE {best_mae:.2f}, mean AIC {best_aic:.1f}"
    )
    return order, seasonal_order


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
        prediction, _ = _sarimax_walk_forward(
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
            prediction, _ = _sarimax_walk_forward(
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
    weekly_seasonality: bool = True,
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
            yearly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_prior_scale=seasonality_prior_scale,
        )
        if holidays:
            model.add_country_holidays(country_name=holidays)
        for feature in features_train.columns:
            model.add_regressor(feature)
        return model

    model = make_model()
    model.fit(training_frame)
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
    return pd.DataFrame(rows, columns=["yhat", "lower", "upper", "trend", "weekly", "holidays"], index=test.index)


def tune_prophet(
    train: pd.Series, features: pd.DataFrame, key: str, holidays: str, log_lines: list[str]
):
    """Select Prophet trend/weekly-seasonality priors using expanding walk-forward folds."""
    validation_days = 7
    folds = [
        (train.iloc[:-2 * validation_days], train.iloc[-2 * validation_days:-validation_days]),
        (train.iloc[:-validation_days], train.iloc[-validation_days:]),
    ]
    candidates = [(0.01, 1.0), (0.01, 10.0), (0.1, 1.0), (0.1, 10.0)]
    scores = []
    for changepoint_scale, seasonality_scale in candidates:
        fold_mae = []
        try:
            for fold_train, validation in folds:
                prediction = fit_prophet(
                    fold_train, validation,
                    features.loc[fold_train.index], features.loc[validation.index], holidays,
                    changepoint_prior_scale=changepoint_scale,
                    seasonality_prior_scale=seasonality_scale,
                )
                fold_mae.append(float(np.mean(np.abs(
                    validation.values - np.maximum(prediction["yhat"].values, 0)
                ))))
            scores.append((float(np.mean(fold_mae)), changepoint_scale, seasonality_scale))
        except Exception as exc:
            logging.warning("Prophet tuning candidate failed for %s: %s", key, exc)
    if not scores:
        raise RuntimeError(f"All Prophet validation candidates failed for '{key}'")
    validation_mae, changepoint_scale, seasonality_scale = min(scores)
    log_lines.append(
        f"[{key}] Prophet tuned by 2x7-day walk-forward MAE: "
        f"changepoint_prior_scale={changepoint_scale:g}, "
        f"seasonality_prior_scale={seasonality_scale:g}; validation MAE {validation_mae:.2f}"
    )
    return changepoint_scale, seasonality_scale


def prophet_feature_importance(
    train: pd.Series,
    features: pd.DataFrame,
    holidays: str,
    changepoint_scale: float,
    seasonality_scale: float,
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all models for one hotel series and save its forecast plot."""
    train, test, features_train, features_test = load_series(data_dir, key, test_ratio)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "[%s] train %s days (%s to %s), test %s days (from %s)",
        key, len(train), train.index[0].date(), train.index[-1].date(), len(test), test.index[0].date(),
    )
    save_diagnostics(train, key, plot_dir, log_lines)
    sarima_order, seasonal_order = tune_sarimax(train, features_train, key, log_lines)
    sarimax_feature_importance(train, features_train, sarima_order, seasonal_order).assign(
        Method="Validation MAE increase"
    ).to_csv(output_dir / f"sarimax_importance_{key}.csv", index=False)
    prophet_changepoint_scale, prophet_seasonality_scale = tune_prophet(
        train, features_train, key, holidays, log_lines
    )
    prophet_feature_importance(
        train, features_train, holidays, prophet_changepoint_scale, prophet_seasonality_scale
    ).assign(Method="Validation MAE increase").to_csv(
        output_dir / f"prophet_importance_{key}.csv", index=False
    )

    forecasts = {
        "Seasonal Naive (weekly)": seasonal_naive(train, test, WEEK),
        "SARIMAX": fit_sarimax(
            train, test, features_train, features_test, sarima_order, seasonal_order, key, output_dir
        ),
        "Prophet": fit_prophet(
            train, test, features_train, features_test, holidays,
            changepoint_prior_scale=prophet_changepoint_scale,
            seasonality_prior_scale=prophet_seasonality_scale,
        ),
    }

    metric_rows = []
    forecast_frames = []
    prophet = forecasts["Prophet"]
    pd.DataFrame({"date": test.index, **{column: prophet[column].values
        for column in ("trend", "weekly", "holidays")}}).to_csv(
            output_dir / f"prophet_components_{key}.csv", index=False
        )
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
    return pd.DataFrame(metric_rows), pd.concat(forecast_frames, ignore_index=True)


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
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []
    all_metrics = []
    all_forecasts = []
    for key in args.keys:
        metrics, forecasts = run_series(
            key, args.data_dir, args.out_dir, args.test_ratio, args.holidays, log_lines
        )
        all_metrics.append(metrics)
        all_forecasts.append(forecasts)

    metrics_path = args.out_dir / "metrics.csv"
    forecasts_path = args.out_dir / "forecasts.csv"
    diagnostics_path = args.out_dir / "diagnostics.txt"
    pd.concat(all_metrics, ignore_index=True).round(3).to_csv(metrics_path, index=False)
    pd.concat(all_forecasts, ignore_index=True).to_csv(forecasts_path, index=False)
    diagnostics_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    logging.info("Saved metrics.csv, forecasts.csv, diagnostics.txt, and plots/ in '%s'", args.out_dir)


if __name__ == "__main__":
    main()
