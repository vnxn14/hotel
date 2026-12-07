import ast
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
if __name__ == "__main__":
    st.set_page_config(
        page_title="Hotel Booking Analytics and Decision Support System",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed_data"
CLASSICAL_DIR = BASE_DIR / "outputs" / "forecasting_classical"


def best_params_path(model_key: str, selected_series: str) -> Path:
    """Resolve tuned parameters for the currently selected hotel or room series."""
    series_key = str(selected_series).strip().replace(" ", "_")
    candidates = [series_key]
    if series_key.lower().startswith("room_") and len(series_key) > len("room_"):
        candidates.append(f"room_{series_key[-1].upper()}")
    candidates.append(series_key.lower())

    for candidate in dict.fromkeys(candidates):
        path = PROCESSED_DIR / f"best_params_{model_key}_{candidate}.json"
        if path.is_file():
            return path
    return PROCESSED_DIR / f"best_params_{model_key}_{series_key}.json"


@st.cache_data
def load_historical_bookings(path: str) -> pd.DataFrame:
    """Read the source booking data once and cache it for the dashboard session."""
    return pd.read_csv(path)


@st.cache_data
def build_historical_weekly_index(
    df: pd.DataFrame, hotel_type: str
) -> pd.DataFrame:
    """Build weekly booking, ADR, cancellation, and cyclical-seasonality history."""
    required_columns = {
        "hotel",
        "arrival_date_year",
        "arrival_date_week_number",
        "adr",
        "is_canceled",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Historical booking data is missing columns: {sorted(missing_columns)}"
        )

    history = df.copy()
    if hotel_type != "All":
        history = history[history["hotel"] == hotel_type]
    if history.empty:
        raise ValueError(f"No historical booking records found for {hotel_type}.")

    week_columns = ["arrival_date_year", "arrival_date_week_number"]
    weekly = history.groupby(week_columns).agg(
        weekly_bookings=("hotel", "size"),
        cancel_rate=("is_canceled", "mean"),
    )
    adr_by_week = (
        history.loc[(history["is_canceled"] == 0) & (history["adr"] > 0)]
        .groupby(week_columns)["adr"]
        .mean()
        .rename("avg_adr")
    )
    weekly = weekly.join(adr_by_week).reset_index()
    overall_valid_adr = history.loc[
        (history["is_canceled"] == 0) & (history["adr"] > 0), "adr"
    ].mean()
    weekly["avg_adr"] = weekly["avg_adr"].fillna(
        0.0 if pd.isna(overall_valid_adr) else overall_valid_adr
    )

    week_number = pd.to_numeric(
        weekly["arrival_date_week_number"], errors="coerce"
    )
    weekly["week_sin"] = np.sin(2 * np.pi * week_number / 52)
    weekly["week_cos"] = np.cos(2 * np.pi * week_number / 52)
    return weekly.sort_values(week_columns).reset_index(drop=True)


def fit_historical_weekly_knn(
    historical_weekly_index: pd.DataFrame,
) -> tuple[NearestNeighbors, StandardScaler]:
    """Scale weekly demand/seasonality features and fit the three-neighbor index."""
    feature_columns = ["weekly_bookings", "week_sin", "week_cos"]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(historical_weekly_index[feature_columns])
    knn_index = NearestNeighbors(n_neighbors=3, metric="euclidean")
    knn_index.fit(scaled_features)
    return knn_index, scaler


def generate_recommendation(
    forecast_value: float,
    historical_median: float,
    target_week_num: int,
    knn_index: NearestNeighbors,
    scaler: StandardScaler,
    historical_weekly_index: pd.DataFrame,
) -> str:
    """Combine nearest-week ADR/cancellation proxies with demand-based actions."""
    if pd.isna(forecast_value) or pd.isna(historical_median) or historical_median <= 0:
        return "Insufficient data for recommendation."

    week_sin = np.sin(2 * np.pi * target_week_num / 52)
    week_cos = np.cos(2 * np.pi * target_week_num / 52)
    query_features = pd.DataFrame(
        [[forecast_value, week_sin, week_cos]],
        columns=["weekly_bookings", "week_sin", "week_cos"],
    )
    scaled_query = scaler.transform(query_features)
    _, neighbor_indices = knn_index.kneighbors(scaled_query, n_neighbors=3)
    similar_weeks = historical_weekly_index.iloc[neighbor_indices[0]]
    recommended_adr = similar_weeks["avg_adr"].mean()
    cancellation_risk = similar_weeks["cancel_rate"].mean()
    diff_pct = ((forecast_value - historical_median) / historical_median) * 100

    proxy_summary = (
        f"Suggested target ADR: {recommended_adr:.2f} (mean for similar weeks)<br>"
        f"Expected cancellation risk: {cancellation_risk:.1%}"
    )
    if diff_pct > 15:
        return (
            f"🔥 HIGH DEMAND ALERT (+{diff_pct:.1f}%):<br>"
            f"{proxy_summary}<br>"
            "- Raise room prices (Dynamic Pricing); benchmark against the suggested ADR<br>"
            "- Tighten booking rules (Min-stay reqs)<br>"
            "- Add extra staff shifts<br>"
            "- Order extra supplies/linens"
        )
    if diff_pct < -15:
        return (
            f"❄️ LOW DEMAND ALERT ({diff_pct:.1f}%):<br>"
            f"{proxy_summary}<br>"
            "- Lower prices & run promotions; use the suggested ADR as a reference<br>"
            "- Boost targeted marketing ads<br>"
            "- Reduce labor costs/shifts<br>"
            "- Delay non-urgent spending"
        )
    return (
        f"✅ NORMAL DEMAND ({diff_pct:.1f}%):<br>"
        f"{proxy_summary}<br>"
        "- Keep pricing near the suggested ADR reference<br>"
        "- Standard pricing and staffing levels<br>"
        "- Proceed with regular operations"
    )

# ==========================================
# 2. DATA LOADING & CACHING
# ==========================================
def load_dashboard_data() -> dict:
    """Load ML, classical-forecast, historical, and dashboard CSV files."""
    out_dir = PROCESSED_DIR

    # Load ML Predictions
    preds_city = pd.read_csv(out_dir / "preds_ml_city.csv", parse_dates=["Date"])
    preds_resort = pd.read_csv(out_dir / "preds_ml_resort.csv", parse_dates=["Date"])
    preds_all = pd.read_csv(out_dir / "preds_ml_all.csv", parse_dates=["Date"])

    room_types_path = out_dir / "top_room_types.json"
    if room_types_path.is_file():
        try:
            room_types = json.loads(room_types_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            room_types = []
    else:
        room_types = []
    if not room_types:
        room_types = sorted(
            path.stem.removeprefix("preds_ml_room_")
            for path in out_dir.glob("preds_ml_room_*.csv")
        )[:3]
    room_type_predictions = {}
    for room_type in room_types:
        prediction_path = out_dir / f"preds_ml_room_{room_type}.csv"
        if prediction_path.is_file():
            room_type_predictions[room_type] = pd.read_csv(prediction_path, parse_dates=["Date"])

    room_classical_path = CLASSICAL_DIR / "room_type_forecasts.csv"
    if room_classical_path.is_file():
        room_classical = pd.read_csv(room_classical_path)
        room_classical["date"] = pd.to_datetime(
            room_classical["date"], format="mixed", errors="coerce"
        )
        for room_type, frame in room_type_predictions.items():
            classical_room = room_classical[room_classical["key"] == f"room_{room_type}"]
            if not classical_room.empty:
                classical_room = classical_room.pivot(
                    index="date", columns="model", values="yhat"
                ).rename_axis("Date").reset_index()
                frame = frame.merge(classical_room, on="Date", how="left")
                room_type_predictions[room_type] = frame

    # Classical results are long-form (one row per date and model); pivot them
    # into columns so they can share the dashboard's weekly chart.
    classical_forecasts = pd.read_csv(CLASSICAL_DIR / "forecasts.csv")
    classical_forecasts["date"] = pd.to_datetime(
        classical_forecasts["date"], format="mixed", errors="coerce"
    )
    classical_forecasts = classical_forecasts[
        classical_forecasts["model"] != "Seasonal Naive (weekly)"
    ]
    classical_forecasts = classical_forecasts.pivot(
        index=["key", "date"], columns="model", values="yhat"
    ).reset_index().rename(columns={"key": "hotel_key", "date": "Date"})
    classical_forecasts.columns.name = None
    classical_interpretation = {}
    for key in ("city", "resort", "all"):
        sarimax_importance_path = CLASSICAL_DIR / f"sarimax_importance_{key}.csv"
        prophet_importance_path = CLASSICAL_DIR / f"prophet_importance_{key}.csv"
        classical_interpretation[key] = {
            "sarimax_importance": pd.read_csv(sarimax_importance_path) if sarimax_importance_path.is_file() else pd.DataFrame(),
            "prophet_importance": pd.read_csv(prophet_importance_path) if prophet_importance_path.is_file() else pd.DataFrame(),
        }

    # Load Historical Training Data (standardizing the date column name to 'Date')
    train_city = pd.read_csv(out_dir / "ts_city_features_train.csv", parse_dates=["arrival_date"])
    train_resort = pd.read_csv(out_dir / "ts_resort_features_train.csv", parse_dates=["arrival_date"])
    train_all = pd.read_csv(out_dir / "ts_all_features_train.csv", parse_dates=["arrival_date"])

    for df in [train_city, train_resort, train_all]:
        df.rename(columns={"arrival_date": "Date"}, inplace=True)

    # Load dashboard tables
    staffing_plan = pd.read_csv(out_dir / "dashboard_staffing_plan.csv")
    ml_metrics = pd.read_csv(out_dir / "evaluation_metrics.csv")
    classical_metrics = pd.read_csv(CLASSICAL_DIR / "metrics.csv")
    classical_metrics = classical_metrics[
        classical_metrics["model"] != "Seasonal Naive (weekly)"
    ]
    classical_metrics = classical_metrics.rename(columns={"key": "Hotel", "model": "Model"})
    classical_metrics["Hotel"] = classical_metrics["Hotel"].map(
        {"city": "City", "resort": "Resort", "all": "All"}
    )
    classical_metrics["Tuning Status"] = "Classical"
    metrics = pd.concat([ml_metrics, classical_metrics], ignore_index=True)
    diagnostics_path = CLASSICAL_DIR / "diagnostics.txt"
    classical_diagnostics = diagnostics_path.read_text(encoding="utf-8") if diagnostics_path.is_file() else ""

    return {
        "preds_city": preds_city,
        "preds_resort": preds_resort,
        "preds_all": preds_all,
        "room_type_predictions": room_type_predictions,
        "classical_forecasts": classical_forecasts,
        "classical_interpretation": classical_interpretation,
        "train_city": train_city,
        "train_resort": train_resort,
        "train_all": train_all,
        "staffing_plan": staffing_plan,
        "metrics": metrics,
        "classical_diagnostics": classical_diagnostics,
    }

try:
    data = load_dashboard_data()
except Exception as e:
    st.error(
        "Error loading dashboard data. Ensure the ML files exist in 'processed_data' "
        "and classical forecasts have been generated in 'outputs/forecasting_classical'. "
        f"Details: {e}"
    )
    st.stop()

# ==========================================
# 3. UI CONTROLS & STATE
# ==========================================
demand_tab, room_tab = st.tabs(["Hotel Demand Forecast", "Room Type Forecast"])
with demand_tab:
    st.title("Demand Forecast & Decision Support")

    control_col1, control_col2 = st.columns(2)
    with control_col1:
        hotel_choice = st.radio("Select Hotel View", ["City", "Resort", "All"], horizontal=True)
    with control_col2:
        view_choice = st.radio(
            "View",
            ["Forecasting", "Models", "Optimization"],
            horizontal=True,
            key="hotel_demand_view",
        )
    hotel_key = hotel_choice.lower()

    if view_choice == "Forecasting":
        model_choice = st.selectbox(
            "Select Forecast Model",
            ["Random Forest", "XGBoost", "SARIMAX", "Prophet", "All Models"],
        )

        # Retrieve selected data
        hotel_key = hotel_choice.lower()
        df_hist = data[f"train_{hotel_key}"]
        df_ml_pred = data[f"preds_{hotel_key}"]
        df_classical_pred = data["classical_forecasts"]
        df_classical_pred = df_classical_pred[df_classical_pred["hotel_key"] == hotel_key].drop(columns="hotel_key")
        df_pred = df_ml_pred.merge(df_classical_pred, on="Date", how="outer")

        # Map dropdown selections to dataset columns
        model_col_map = {
            "Random Forest": "pred_rf",
            "XGBoost": "pred_xgboost",
            "SARIMAX": "SARIMAX",
            "Prophet": "Prophet",
        }

        # ==========================================
        # 5. DATA PREPARATION (WEEKLY AGGREGATION)
        # ==========================================
        # Aggregate to weekly numbers for the main line chart
        hist_weekly = df_hist.set_index("Date")["y_bookings"].resample("W-SUN").sum().reset_index()
        # The ML prediction file contains actual y_bookings for the held-out
        # test dates. Aggregate those same dates to weeks for an apples-to-apples
        # comparison with the weekly model forecasts.
        actual_test_weekly = (
            df_ml_pred.set_index("Date")["y_bookings"]
            .resample("W-SUN")
            .sum()
            .reset_index()
        )
        pred_weekly = df_pred.set_index("Date").resample("W-SUN").sum().reset_index()

        # Calculate the weekly historical median to drive the recommendation system
        hist_weekly_median = df_hist["y_bookings"].median() * 7

        historical_bookings = load_historical_bookings(
            str(BASE_DIR / "hotel_bookings.csv")
        )
        historical_hotel_type = {
            "City": "City Hotel",
            "Resort": "Resort Hotel",
            "All": "All",
        }[hotel_choice]
        historical_weekly_index = build_historical_weekly_index(
            historical_bookings, historical_hotel_type
        )
        knn_index, knn_scaler = fit_historical_weekly_knn(
            historical_weekly_index
        )
        forecast_week_numbers = (
            pd.to_datetime(pred_weekly["Date"]).dt.isocalendar().week.astype(int)
        )

        # ==========================================
        # 6. MAIN CHART: FORECAST VISUALIZATION
        # ==========================================
        st.subheader(f"Weekly Booking Demand ({hotel_choice} Hotel) - {model_choice}")

        fig_forecast = go.Figure()

        # Plot: Historical Baseline
        fig_forecast.add_trace(go.Scatter(
            x=hist_weekly["Date"],
            y=hist_weekly["y_bookings"],
            mode="lines",
            name="Historical History",
            line=dict(color="#4b5563")
        ))

        # Plot: Forecast Line(s)
        if model_choice == "All Models":
            models_to_plot = {
                "Random Forest": {"column": "pred_rf", "color": "#00d2b4"},
                "XGBoost": {"column": "pred_xgboost", "color": "#ff6b6b"},
                "SARIMAX": {"column": "SARIMAX", "color": "#58d68d"},
                "Prophet": {"column": "Prophet", "color": "#ec7063"},
            }
            last_hist_date = hist_weekly["Date"].iloc[-1]
            last_hist_value = hist_weekly["y_bookings"].iloc[-1]

            for name, model in models_to_plot.items():
                col_name = model["column"]
                recommendations = [
                    generate_recommendation(
                        forecast_value=value,
                        historical_median=hist_weekly_median,
                        target_week_num=week_number,
                        knn_index=knn_index,
                        scaler=knn_scaler,
                        historical_weekly_index=historical_weekly_index,
                    )
                    for value, week_number in zip(
                        pred_weekly[col_name], forecast_week_numbers
                    )
                ]

                fig_forecast.add_trace(go.Scatter(
                    # Start from the last historical observation so both forecasts visibly
                    # branch off the same baseline point.
                    x=pd.concat([pd.Series([last_hist_date]), pred_weekly["Date"]], ignore_index=True),
                    y=pd.concat([pd.Series([last_hist_value]), pred_weekly[col_name]], ignore_index=True),
                    mode="lines",
                    name=f"Forecast ({name})",
                    line=dict(color=model["color"]),
                    hovertemplate=(
                        f"<b>Week:</b> %{{x}}<br><b>{name}:</b> %{{y:.0f}} bookings"
                        "<br><br>%{customdata}<extra></extra>"
                    ),
                    customdata=["Historical baseline"] + recommendations,
                    showlegend=True
                ))
        else:
            selected_col = model_col_map[model_choice]
            pred_weekly["Recommendation"] = [
                generate_recommendation(
                    forecast_value=value,
                    historical_median=hist_weekly_median,
                    target_week_num=week_number,
                    knn_index=knn_index,
                    scaler=knn_scaler,
                    historical_weekly_index=historical_weekly_index,
                )
                for value, week_number in zip(
                    pred_weekly[selected_col], forecast_week_numbers
                )
            ]

            fig_forecast.add_trace(go.Scatter(
                x=pred_weekly["Date"],
                y=pred_weekly[selected_col],
                mode="lines",
                name="Forecast",
                line=dict(color="#00d2b4"),
                hovertemplate=(
                    "<b>Week:</b> %{x}<br><b>Forecast:</b> %{y:.0f} bookings"
                    "<br><br>%{customdata}<extra></extra>"
                ),
                customdata=pred_weekly["Recommendation"],
            ))

        # Show actual bookings over the same held-out dates as the forecasts.
        # Draw this last so the comparison line remains visible where it overlaps
        # the forecast lines.
        fig_forecast.add_trace(go.Scatter(
            x=actual_test_weekly["Date"],
            y=actual_test_weekly["y_bookings"],
            mode="lines",
            name="Actual Bookings (test period)",
            line=dict(color="#111827", dash="dash", width=2),
            hovertemplate=(
                "<b>Week:</b> %{x}<br>"
                "<b>Actual bookings:</b> %{y:.0f}<extra></extra>"
            ),
        ))

        # Chart Styling
        fig_forecast.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            font_color="#1f2937",
            legend=dict(font=dict(color="#1f2937")),
            hovermode="closest",
            hoverlabel=dict(align="left"),
            height=400,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        st.plotly_chart(fig_forecast, width="stretch")
        st.subheader("Staff Planning")
        st.caption(
            "Front desk staffing uses one person per 600 forecast bookings. "
            "Housekeeping uses one person per 75 recorded room-nights in this backtest."
        )
        if model_choice == "All Models":
            booking_columns = ["y_bookings", *model_col_map.values()]
            comparable_days = (
                df_pred.set_index("Date")
                .reindex(columns=booking_columns)
                .dropna()
            )
            weeks = comparable_days.resample("W-SUN")
            weekly_totals = weeks.sum().loc[weeks.size().eq(7)]
            if not weekly_totals.empty:
                weekly_mae = (
                    weekly_totals[list(model_col_map.values())]
                    .sub(weekly_totals["y_bookings"], axis=0)
                    .abs()
                    .mean()
                    .rename(index={column: model for model, column in model_col_map.items()})
                )
                recommended_model = weekly_mae.idxmin()
                st.markdown(
                    f"**Recommended for front desk planning: {recommended_model}** "
                    f"had the lowest weekly MAE ({weekly_mae[recommended_model]:.2f} "
                    f"bookings per week across {len(weekly_totals)} complete test weeks)."
                )
            else:
                st.info("A model recommendation requires a complete test week shared by all four models.")
        staffing_models = (
            list(model_col_map)
            if model_choice == "All Models"
            else [model_choice]
        )
        staffing_plan_frames = []
        for staffing_model in staffing_models:
            prediction_column = model_col_map[staffing_model]
            if prediction_column not in pred_weekly.columns:
                continue

            weekly_staffing = pred_weekly[
                ["Date", prediction_column, "y_room_nights"]
            ].head(4).copy()
            weekly_staffing = weekly_staffing.rename(
                columns={
                    prediction_column: "Forecast_Bookings",
                    "y_room_nights": "Forecast_Room_Nights",
                }
            )
            weekly_staffing["Week"] = [
                f"Week {week_number}"
                for week_number in range(1, len(weekly_staffing) + 1)
            ]
            weekly_staffing["Front_Desk"] = weekly_staffing[
                "Forecast_Bookings"
            ].apply(lambda value: math.ceil(value / 600) if pd.notna(value) else 0)
            weekly_staffing["Housekeeping"] = weekly_staffing[
                "Forecast_Room_Nights"
            ].apply(lambda value: math.ceil(value / 75) if pd.notna(value) else 0)
            weekly_staffing.insert(0, "Model", staffing_model)
            staffing_plan_frames.append(
                weekly_staffing[
                    [
                        "Date",
                        "Week",
                        "Model",
                        "Forecast_Bookings",
                        "Front_Desk",
                        "Housekeeping",
                    ]
                ]
            )

        if staffing_plan_frames:
            staffing_plan = pd.concat(staffing_plan_frames, ignore_index=True).sort_values(
                "Week", kind="stable", ignore_index=True
            )
            highlighted_rows = pd.Index([])
            if model_choice == "All Models":
                actual_by_week = actual_test_weekly.set_index("Date")["y_bookings"]
                weekly_errors = staffing_plan["Forecast_Bookings"].sub(
                    staffing_plan["Date"].map(actual_by_week)
                ).abs()
                complete_comparisons = weekly_errors.groupby(staffing_plan["Date"]).transform(
                    "count"
                ).eq(len(model_col_map))
                lowest_error = weekly_errors.groupby(staffing_plan["Date"]).transform("min")
                highlighted_rows = staffing_plan.index[
                    complete_comparisons & weekly_errors.eq(lowest_error)
                ]
                if len(highlighted_rows):
                    st.caption(
                        "Highlighted rows had the closest forecast to actual bookings in each "
                        "displayed test week. The overall recommendation above is for planning ahead."
                    )
            staffing_plan = staffing_plan.drop(columns="Date")
            staffing_plan["Forecast_Bookings"] = staffing_plan[
                "Forecast_Bookings"
            ].round().astype("Int64")
            if len(highlighted_rows):
                staffing_display = staffing_plan.style.apply(
                    lambda row: [
                        "background-color: #dcfce7; color: #14532d; font-weight: bold"
                        if row.name in highlighted_rows else ""
                    ] * len(row),
                    axis=1,
                )
            else:
                staffing_display = staffing_plan
            st.dataframe(staffing_display, hide_index=True, width="stretch")
        else:
            st.info("Staff planning is not available for the selected model and hotel.")
    elif view_choice == "Models":
        st.title("Models")
        st.markdown("### Model Comparison")
        hotel_metrics = data["metrics"]
        hotel_metrics = hotel_metrics[
            ~hotel_metrics["Hotel"].astype(str).str.contains("Room", case=False, na=False)
        ]
        hotel_metrics = hotel_metrics[hotel_metrics["Hotel"] == hotel_choice]
        if "Tuning Status" in hotel_metrics.columns:
            status_order = {"Default Baseline": 0, "Tuned": 1, "Classical": 2}
            hotel_metrics = hotel_metrics.assign(
                _status_order=hotel_metrics["Tuning Status"].map(status_order).fillna(3)
            ).sort_values(["Model", "_status_order"]).drop(columns="_status_order")
            hotel_metrics = hotel_metrics[hotel_metrics["Tuning Status"] != "Default Baseline"]
            hotel_metrics = hotel_metrics.drop(columns="Tuning Status")
        metric_columns = [
            column for column in ("MAE", "RMSE", "MASE")
            if column in hotel_metrics.columns
        ]

        def highlight_best_error(values: pd.Series) -> list[str]:
            numeric_values = pd.to_numeric(values, errors="coerce")
            best_value = numeric_values.min()
            return [
                "background-color: #cce8d1"
                if pd.notna(value) and value == best_value else ""
                for value in numeric_values
            ]

        styled_metrics = hotel_metrics.style.apply(
            highlight_best_error, subset=metric_columns, axis=0
        )
        st.dataframe(styled_metrics, hide_index=True, width="stretch")

        st.markdown("### Feature Importance (Top 10)")
        imp_col1, imp_col2 = st.columns(2)

        # XGBoost Chart
        xgb_imp_path = PROCESSED_DIR / f"feature_importance_xgb_{hotel_key}.csv"
        if os.path.exists(xgb_imp_path):
            df_xgb = pd.read_csv(xgb_imp_path).head(10)
            with imp_col1:
                st.markdown("**XGBoost**")
                fig_xgb = px.bar(df_xgb, x="Importance", y="Feature", orientation='h')
                fig_xgb.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#1f2937", height=300, margin=dict(l=0, r=0, t=0, b=0))
                fig_xgb.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_xgb, width="stretch")

        # Random Forest Chart
        rf_imp_path = PROCESSED_DIR / f"feature_importance_rf_{hotel_key}.csv"
        if os.path.exists(rf_imp_path):
            df_rf = pd.read_csv(rf_imp_path).head(10)
            with imp_col2:
                st.markdown("**Random Forest**")
                fig_rf = px.bar(df_rf, x="Importance", y="Feature", orientation='h')
                fig_rf.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#1f2937", height=300, margin=dict(l=0, r=0, t=0, b=0))
                fig_rf.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_rf, width="stretch")

        interpretation = data["classical_interpretation"][hotel_key]
        sarimax_importance = interpretation["sarimax_importance"]
        prophet_importance = interpretation["prophet_importance"]

        classical_imp_col1, classical_imp_col2 = st.columns(2)
        with classical_imp_col1:
            st.markdown("**SARIMAX**")
            if not sarimax_importance.empty and "Method" in sarimax_importance.columns:
                fig_sarimax_imp = px.bar(
                    sarimax_importance.head(10).sort_values("Importance", ascending=False),
                    x="Importance", y="Feature", orientation="h",
                    labels={"Importance": "Increase in validation MAE (bookings/day)"},
                )
                fig_sarimax_imp.update_layout(
                    plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#1f2937",
                    height=300, margin=dict(l=0, r=0, t=0, b=0),
                )
                fig_sarimax_imp.add_vline(x=0, line_color="#6b7280", line_width=1)
                fig_sarimax_imp.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_sarimax_imp, width="stretch")
            else:
                st.info("Run forecast_classical.py to calculate SARIMAX validation-MAE importance.")
        with classical_imp_col2:
            st.markdown("**Prophet**")
            if not prophet_importance.empty and "Method" in prophet_importance.columns:
                fig_prophet_imp = px.bar(
                    prophet_importance.sort_values("Importance", ascending=False),
                    x="Importance", y="Feature", orientation="h",
                    labels={"Importance": "Increase in validation MAE (bookings/day)"},
                )
                fig_prophet_imp.update_layout(
                    plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#1f2937",
                    height=300, margin=dict(l=0, r=0, t=0, b=0),
                )
                fig_prophet_imp.add_vline(x=0, line_color="#6b7280", line_width=1)
                fig_prophet_imp.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_prophet_imp, width="stretch")
            else:
                st.info("Run forecast_classical.py to calculate Prophet validation-MAE importance.")
    else:  # Optimization
        st.title("Optimization")
        st.markdown("### Training and Tuning Loss Curves")
        selected_tuning_model = st.selectbox(
            "Select Model for Loss Curves",
            ["XGBoost", "Random Forest", "SARIMAX", "Prophet"],
        )
        if selected_tuning_model in ("XGBoost", "Random Forest"):
            if selected_tuning_model == "XGBoost":
                st.caption("Training and test MAE at each boosting round for the tuned XGBoost model.")
                iteration_label = "Boosting round"
                evaluation_label = "Test Loss"
            else:
                st.caption("Mean training and cross-validation MAE for each Random Forest tuning candidate.")
                iteration_label = "Candidate trial"
                evaluation_label = "Cross-validation Loss"
            loss_curve_files = {
                "XGBoost": f"loss_curve_xgb_{hotel_key}.csv",
                "Random Forest": f"loss_curve_rf_{hotel_key}.csv",
            }
            loss_curve_path = PROCESSED_DIR / loss_curve_files[selected_tuning_model]
            if loss_curve_path.is_file():
                loss_curve = pd.read_csv(loss_curve_path)
                iteration_column = "Iteration" if "Iteration" in loss_curve.columns else "Trial_Iteration"
                loss_curve = loss_curve.rename(columns={
                    iteration_column: "Iteration",
                    "Train_Loss": "Train Loss",
                    "Test_Loss": evaluation_label,
                })
                loss_curve_long = loss_curve.melt(
                    id_vars="Iteration",
                    value_vars=["Train Loss", evaluation_label],
                    var_name="Loss Type",
                    value_name="Loss",
                )
                fig_loss = px.line(
                    loss_curve_long,
                    x="Iteration",
                    y="Loss",
                    color="Loss Type",
                    markers=True,
                    labels={"Iteration": iteration_label, "Loss": "MAE (bookings/day)"},
                )
                fig_loss.update_layout(
                    plot_bgcolor="#ffffff",
                    paper_bgcolor="#ffffff",
                    font_color="#1f2937",
                    height=420,
                    margin=dict(l=10, r=10, t=30, b=10),
                )
                st.plotly_chart(fig_loss, width="stretch")
            else:
                st.info(f"Loss curve is not available yet. Run train_ml_forecast.py to create {loss_curve_path.name}.")
        else:
            loss_curve_path = CLASSICAL_DIR / "tuning_loss_curves.csv"
            if loss_curve_path.is_file():
                loss_curve = pd.read_csv(loss_curve_path)
                loss_curve = loss_curve[
                    (loss_curve["key"] == hotel_key)
                    & (loss_curve["model"] == selected_tuning_model)
                ].sort_values("trial")
                if not loss_curve.empty:
                    fig_loss = px.line(
                        loss_curve,
                        x="trial",
                        y=["Train Loss", "Validation Loss"],
                        markers=True,
                        hover_data={"configuration": True, "trial": True},
                        labels={
                            "trial": "Candidate trial (0 = default settings)",
                            "value": "MAE (bookings/day)",
                            "variable": "Loss Type",
                        },
                    )
                    fig_loss.update_layout(
                        plot_bgcolor="#ffffff",
                        paper_bgcolor="#ffffff",
                        font_color="#1f2937",
                        height=420,
                        margin=dict(l=10, r=10, t=30, b=10),
                    )
                    st.plotly_chart(fig_loss, width="stretch")
                else:
                    st.info("Loss curve is not available for this hotel. Run forecast_classical.py.")
            else:
                st.info("Loss curve is not available yet. Run forecast_classical.py to create tuning_loss_curves.csv.")

        st.markdown("### Default vs Tuned Model Performance")

        metric_columns = ["MAE", "RMSE", "MASE"]
        comparison_tables = {}
        ml_comparison = data["metrics"]
        ml_comparison = ml_comparison[
            (~ml_comparison["Hotel"].astype(str).str.contains("Room", case=False, na=False))
            & (ml_comparison["Hotel"] == hotel_choice)
            & (ml_comparison["Model"].isin(["Random Forest", "XGBoost"]))
        ]
        for model_name in ("Random Forest", "XGBoost"):
            model_rows = ml_comparison[ml_comparison["Model"] == model_name]
            default_row = model_rows[model_rows["Tuning Status"] == "Default Baseline"]
            tuned_row = model_rows[model_rows["Tuning Status"] == "Tuned"]
            if not default_row.empty and not tuned_row.empty:
                comparison_tables[model_name] = pd.DataFrame([
                    {"Status": "Default", **{metric: float(default_row.iloc[0][metric]) for metric in metric_columns}},
                    {"Status": "Tuned", **{metric: float(tuned_row.iloc[0][metric]) for metric in metric_columns}},
                ])

        classical_comparison_path = CLASSICAL_DIR / "tuning_comparison.csv"
        if classical_comparison_path.is_file():
            classical_comparison = pd.read_csv(classical_comparison_path)
            required_metrics = {"key", "model", "status", *metric_columns}
            if required_metrics.issubset(classical_comparison.columns):
                classical_comparison = classical_comparison[
                    (classical_comparison["key"] == hotel_key)
                    & (classical_comparison["model"].isin(["SARIMAX", "Prophet"]))
                ]
                for model_name in ("SARIMAX", "Prophet"):
                    model_rows = classical_comparison[classical_comparison["model"] == model_name]
                    default_row = model_rows[model_rows["status"] == "Default"]
                    tuned_row = model_rows[model_rows["status"] == "Tuned"]
                    if not default_row.empty and not tuned_row.empty:
                        comparison_tables[model_name] = pd.DataFrame([
                            {"Status": "Default", **{metric: float(default_row.iloc[0][metric]) for metric in metric_columns}},
                            {"Status": "Tuned", **{metric: float(tuned_row.iloc[0][metric]) for metric in metric_columns}},
                        ])
            else:
                st.info(
                    "Classical RMSE and MASE comparison data is not available yet. "
                    "Rerun forecast_classical.py to regenerate tuning_comparison.csv."
                )
        else:
            st.info(
                "Classical comparison data is missing. Run forecast_classical.py "
                "to generate tuning_comparison.csv."
            )

        def highlight_best_tuning_metric(values: pd.Series) -> list[str]:
            numeric_values = pd.to_numeric(values, errors="coerce")
            best_value = numeric_values.min()
            return [
                "background-color: #cce8d1"
                if pd.notna(value) and value == best_value else ""
                for value in numeric_values
            ]

        model_rows = st.columns(2)
        for model_name, column in zip(("Random Forest", "XGBoost"), model_rows):
            with column:
                st.markdown(f"**{model_name}**")
                if model_name in comparison_tables:
                    table = comparison_tables[model_name].style.apply(
                        highlight_best_tuning_metric, subset=metric_columns, axis=0
                    ).format({metric: "{:.4f}" for metric in metric_columns})
                    st.dataframe(table, hide_index=True, width="stretch")
                else:
                    st.info("Default and tuned metrics are not available.")

        classical_model_rows = st.columns(2)
        for model_name, column in zip(("SARIMAX", "Prophet"), classical_model_rows):
            with column:
                st.markdown(f"**{model_name}**")
                if model_name in comparison_tables:
                    table = comparison_tables[model_name].style.apply(
                        highlight_best_tuning_metric, subset=metric_columns, axis=0
                    ).format({metric: "{:.4f}" for metric in metric_columns})
                    st.dataframe(table, hide_index=True, width="stretch")
                else:
                    st.info(
                        "Default and tuned metrics are not available. "
                        "Run forecast_classical.py after updating it."
                    )

        st.markdown("### Hyperparameter Tuning")
        tuning_top_left, tuning_top_right = st.columns(2)
        for column, model_label, model_key in zip(
            (tuning_top_left, tuning_top_right), ("XGBoost", "Random Forest"), ("xgb", "rf")
        ):
            with column:
                params_path = best_params_path(model_key, hotel_key)
                st.markdown(f"**{model_label} optimal parameters**")
                if params_path.is_file():
                    try:
                        params = json.loads(params_path.read_text(encoding="utf-8"))
                        params_table = pd.DataFrame(
                            [
                                {
                                    "Hyperparameter": parameter,
                                    "Optimal Tuned Value": (
                                        json.dumps(value) if isinstance(value, (dict, list)) else value
                                    ),
                                }
                                for parameter, value in sorted(params.items())
                            ],
                            columns=["Hyperparameter", "Optimal Tuned Value"],
                        )
                        params_table["Optimal Tuned Value"] = params_table["Optimal Tuned Value"].astype(str)
                        st.dataframe(
                            params_table,
                            hide_index=True,
                            width="stretch",
                            key=f"hotel_params_{model_key}_{hotel_key}",
                        )
                    except (OSError, json.JSONDecodeError, AttributeError) as exc:
                        st.info(f"(Model not yet tuned): could not read parameter file ({exc}).")
                else:
                    st.info("(Model not yet tuned)")

        tuning_bottom_left, tuning_bottom_right = st.columns(2)
        with tuning_bottom_left:
            st.markdown("**SARIMAX optimal parameters**")
            sarimax_line = next(
                (line for line in data["classical_diagnostics"].splitlines()
                 if line.startswith((
                     f"[{hotel_key}] SARIMAX tuned",
                     f"[{hotel_key}] SARIMAX evaluated",
                 ))),
                None,
            )
            if sarimax_line:
                if "; selected " in sarimax_line:
                    selected_orders = sarimax_line.split("; selected ", 1)[1].split("; validation", 1)[0]
                else:
                    selected_orders = sarimax_line.split(": ", 1)[-1].split("; validation", 1)[0]
                validation_summary = sarimax_line.split("; validation ", 1)[-1]
                try:
                    order, seasonal_order = [
                        ast.literal_eval(part.strip()) for part in selected_orders.split(" x ", 1)
                    ]
                    sarimax_params = pd.DataFrame([
                        {"Hyperparameter": "p (AR order)", "Optimal Tuned Value": order[0]},
                        {"Hyperparameter": "d (differencing order)", "Optimal Tuned Value": order[1]},
                        {"Hyperparameter": "q (MA order)", "Optimal Tuned Value": order[2]},
                        {"Hyperparameter": "P (seasonal AR order)", "Optimal Tuned Value": seasonal_order[0]},
                        {"Hyperparameter": "D (seasonal differencing order)", "Optimal Tuned Value": seasonal_order[1]},
                        {"Hyperparameter": "Q (seasonal MA order)", "Optimal Tuned Value": seasonal_order[2]},
                        {"Hyperparameter": "s (seasonal period)", "Optimal Tuned Value": seasonal_order[3]},
                    ])
                    sarimax_params["Optimal Tuned Value"] = sarimax_params["Optimal Tuned Value"].astype(str)
                    st.dataframe(sarimax_params, hide_index=True, width="stretch")
                except (ValueError, SyntaxError, IndexError, TypeError):
                    st.info(f"Could not parse the selected SARIMAX order: {selected_orders}")
            else:
                st.info("Run forecast_classical.py to generate the SARIMAX tuning details.")

        with tuning_bottom_right:
            st.markdown("**Prophet optimal parameters**")
            prophet_line = next(
                (line for line in data["classical_diagnostics"].splitlines()
                 if line.startswith((
                     f"[{hotel_key}] Prophet tuned",
                     f"[{hotel_key}] Prophet evaluated",
                 ))),
                None,
            )
            if prophet_line:
                if " evaluated " in prophet_line:
                    selected_params = prophet_line.split("; ", 1)[1].split("; validation", 1)[0]
                else:
                    selected_params = prophet_line.split("MAE: ", 1)[-1].split("; validation", 1)[0]
                validation_mae = prophet_line.split("; validation MAE ", 1)[-1]
                try:
                    prophet_params = ast.literal_eval(selected_params)
                    prophet_table = pd.DataFrame([
                        {"Hyperparameter": parameter, "Optimal Tuned Value": value}
                        for parameter, value in prophet_params.items()
                    ])
                    prophet_table["Optimal Tuned Value"] = prophet_table["Optimal Tuned Value"].astype(str)
                    st.dataframe(prophet_table, hide_index=True, width="stretch")
                except (ValueError, SyntaxError, AttributeError):
                    st.info(f"Could not parse the selected Prophet settings: {selected_params}")
            else:
                st.info("Run forecast_classical.py to generate the Prophet tuning details.")

with room_tab:
    room_view_choice = st.radio(
        "View",
        ["Forecasting", "Models", "Optimization"],
        horizontal=True,
        key="room_demand_view",
    )

    if room_view_choice == "Forecasting":
        st.title("Room Type Demand Forecast")
        room_forecast_model = st.selectbox(
            "Select Model for Room Type Forecast",
            ["XGBoost", "Random Forest", "SARIMAX", "Prophet"],
        )
        room_prediction_column = {
            "XGBoost": "pred_xgboost",
            "Random Forest": "pred_rf",
            "SARIMAX": "SARIMAX",
            "Prophet": "Prophet",
        }[room_forecast_model]
        room_type_predictions = data["room_type_predictions"]
        available_room_predictions = {
            room_type: frame
            for room_type, frame in room_type_predictions.items()
            if not frame.empty and {"Date", room_prediction_column}.issubset(frame.columns)
        }

        st.subheader("Recent Actuals and Predicted Demand by Room Type")
        room_types = ["A", "D", "E"]
        sample_values = {
            "A": {"Historical": [110, 118, 115, 121], "Predicted": [128, 142, 136, 151]},
            "D": {"Historical": [68, 72, 70, 75], "Predicted": [76, 83, 91, 88]},
            "E": {"Historical": [48, 52, 50, 55], "Predicted": [54, 61, 58, 67]},
        }
        dummy_dates = pd.date_range("2026-01-05", periods=8, freq="7D")
        dummy_demand_mix = pd.DataFrame(
            [
                {
                    "Date": date,
                    "Room Type": room_type,
                    "Volume": volume,
                    "Type": data_type,
                }
                for room_type, type_values in sample_values.items()
                for data_type, volumes in type_values.items()
                for date, volume in zip(
                    dummy_dates[:4] if data_type == "Historical" else dummy_dates[4:],
                    volumes,
                )
            ],
            columns=["Date", "Room Type", "Volume", "Type"],
        )

        valid_room_predictions = {
            room_type: frame.sort_values("Date").copy()
            for room_type, frame in available_room_predictions.items()
            if room_type in room_types and not frame.empty
        }
        if not valid_room_predictions:
            st.info(
                "Room type forecasts are not available yet. Run train_ml_forecast.py to generate "
                "XGBoost and Random Forest predictions. Run forecast_room_types.py for SARIMAX "
                "and Prophet forecasts."
            )
        forecast_start = min(
            (pd.to_datetime(frame["Date"]).min() for frame in valid_room_predictions.values()),
            default=pd.Timestamp("2026-01-05"),
        )
        forecast_end = forecast_start + pd.Timedelta(days=28)
        demand_parts = []
        used_sample_data = False

        for room_type in room_types:
            predictions = valid_room_predictions.get(room_type)
            history_path = PROCESSED_DIR / f"ts_room_{room_type}_features_train.csv"
            if predictions is not None and history_path.is_file():
                prediction_rows = predictions[["Date", room_prediction_column]].copy()
                prediction_rows["Date"] = pd.to_datetime(
                    prediction_rows["Date"], errors="coerce"
                )
                prediction_rows = prediction_rows[
                    prediction_rows["Date"].between(
                        forecast_start, forecast_end, inclusive="left"
                    )
                ].head(28)
                prediction_rows = prediction_rows.rename(
                    columns={room_prediction_column: "Volume"}
                )
                prediction_rows["Room Type"] = room_type
                prediction_rows["Type"] = "Predicted"

                historical = pd.read_csv(
                    history_path, parse_dates=["arrival_date"]
                )
                test_path = PROCESSED_DIR / f"ts_room_{room_type}_features_test.csv"
                actual_test = (
                    pd.read_csv(test_path, parse_dates=["arrival_date"])
                    if test_path.is_file()
                    else pd.DataFrame()
                )
                if {"arrival_date", "y_bookings"}.issubset(historical.columns):
                    historical = historical.rename(
                        columns={"arrival_date": "Date", "y_bookings": "Volume"}
                    )
                    historical["Date"] = pd.to_datetime(
                        historical["Date"], errors="coerce"
                    )
                    historical = historical[
                        historical["Date"].between(
                            forecast_start - pd.Timedelta(days=28),
                            forecast_start,
                            inclusive="left",
                        )
                    ][["Date", "Volume"]].tail(28)
                    historical["Room Type"] = room_type
                    historical["Type"] = "Historical"
                else:
                    historical = pd.DataFrame()

                if {"arrival_date", "y_bookings"}.issubset(actual_test.columns):
                    actual_rows = actual_test.rename(
                        columns={"arrival_date": "Date", "y_bookings": "Volume"}
                    )
                    actual_rows["Date"] = pd.to_datetime(
                        actual_rows["Date"], errors="coerce"
                    )
                    actual_rows = actual_rows[
                        actual_rows["Date"].between(
                            forecast_start, forecast_end, inclusive="left"
                        )
                    ][["Date", "Volume"]].head(28)
                    actual_rows["Room Type"] = room_type
                    actual_rows["Type"] = "Actual (test)"
                else:
                    actual_rows = pd.DataFrame()

                if not historical.empty and not prediction_rows.empty:
                    demand_parts.extend([historical, actual_rows, prediction_rows])
                    continue

            sample_rows = dummy_demand_mix[
                dummy_demand_mix["Room Type"] == room_type
            ].copy()
            sample_offsets = pd.to_timedelta(
                [-28, -21, -14, -7, 0, 7, 14, 21], unit="D"
            )
            sample_rows["Date"] = forecast_start + sample_offsets
            demand_parts.append(sample_rows)
            used_sample_data = True

        demand_mix = pd.concat(
            demand_parts, ignore_index=True
        ).sort_values(["Room Type", "Date"])
        if used_sample_data:
            st.caption(
                "Illustrative sample values fill in where historical or forecast files are unavailable."
            )

        fig_room_mix = px.line(
            demand_mix,
            x="Date",
            y="Volume",
            color="Room Type",
            line_dash="Type",
            line_dash_map={
                "Historical": "solid",
                "Actual (test)": "dot",
                "Predicted": "solid",
            },
            color_discrete_map={"A": "#008c78", "D": "#e58b22", "E": "#6172c9"},
            category_orders={
                "Room Type": room_types,
                "Type": ["Historical", "Actual (test)", "Predicted"],
            },
            labels={"Date": "Date", "Volume": "Bookings", "Type": "Series"},
        )
        room_colors = {"A": "#008c78", "D": "#e58b22", "E": "#6172c9"}
        for trace in fig_room_mix.data:
            room_type = trace.name.split(",")[0]
            is_historical = "Historical" in trace.name
            is_actual = "Actual (test)" in trace.name
            trace.update(
                mode="lines",
                line={
                    "color": "#000000" if is_historical else room_colors[room_type],
                    "dash": "dot" if is_actual else "solid",
                    "width": 2.5 if is_actual else 1.5,
                },
            )
        fig_room_mix.add_shape(
            type="line",
            x0=forecast_start,
            x1=forecast_start,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(dash="dot", color="#374151"),
        )
        fig_room_mix.add_annotation(
            x=forecast_start,
            y=1,
            yref="paper",
            text="Forecast start",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
        )
        fig_room_mix.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            font_color="#1f2937",
            height=420,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_room_mix, width="stretch")

        st.markdown("### 📝 Operational Suggestions")

        def generate_room_recommendation(
            room_type: str, pred_vol: float, hist_vol: float
        ) -> str:
            """Return room-specific operational advice from its 4-week volume change."""
            if hist_vol > 0:
                diff_pct = ((pred_vol - hist_vol) / hist_vol) * 100
            else:
                diff_pct = 100.0 if pred_vol > 0 else 0.0

            if diff_pct > 15:
                return (
                    f"**Room Type {room_type} — 🔥 High Demand (+{diff_pct:.1f}%)**<br>"
                    "Maintain strict pricing and prioritize housekeeping for this room type."
                )
            if diff_pct < -15:
                return (
                    f"**Room Type {room_type} — ❄️ Low Demand ({diff_pct:.1f}%)**<br>"
                    "Run targeted promotions and consider using this room type for check-in upgrades."
                )
            return (
                f"**Room Type {room_type} — ✅ Normal Demand ({diff_pct:+.1f}%)**<br>"
                "Maintain standard pricing, housekeeping, and operating procedures."
            )

        room_volume_summary = (
            demand_mix.groupby(["Room Type", "Type"])["Volume"]
            .sum()
            .unstack(fill_value=0)
            .reindex(room_types, fill_value=0)
            .reindex(columns=["Historical", "Predicted"], fill_value=0)
        )
        suggestion_columns = st.columns(3)
        for column, room_type in zip(suggestion_columns, room_types):
            hist_vol = float(room_volume_summary.loc[room_type, "Historical"])
            pred_vol = float(room_volume_summary.loc[room_type, "Predicted"])
            with column:
                st.markdown(
                    generate_room_recommendation(room_type, pred_vol, hist_vol),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Previous 4 weeks: {hist_vol:,.0f} bookings · "
                    f"Forecast 4 weeks: {pred_vol:,.0f} bookings"
                )

    elif room_view_choice == "Models":
        st.title("Room Type Models")
        st.subheader("Room Type Model Metrics")

        metric_columns = ["MAE", "RMSE", "MASE"]
        room_metric_frames = []

        ml_metrics_path = PROCESSED_DIR / "evaluation_metrics.csv"
        if ml_metrics_path.is_file():
            ml_room_metrics = pd.read_csv(ml_metrics_path)
            ml_room_metrics = ml_room_metrics[
                ml_room_metrics["Hotel"].astype(str).str.contains(
                    "Room", case=False, na=False
                )
                & ml_room_metrics["Model"].isin(["XGBoost", "Random Forest"])
                & (ml_room_metrics["Tuning Status"] == "Tuned")
            ]
            room_metric_frames.append(ml_room_metrics)

        classical_metrics_path = CLASSICAL_DIR / "room_type_metrics.csv"
        if classical_metrics_path.is_file():
            classical_room_metrics = pd.read_csv(classical_metrics_path)
            classical_room_metrics = classical_room_metrics[
                classical_room_metrics["Hotel"].astype(str).str.contains(
                    "Room", case=False, na=False
                )
                & classical_room_metrics["Model"].isin(["SARIMAX", "Prophet"])
                & (classical_room_metrics["Tuning Status"] == "Tuned")
            ]
            room_metric_frames.append(classical_room_metrics)

        if room_metric_frames:
            room_metrics = pd.concat(room_metric_frames, ignore_index=True)
            required_columns = ["Hotel", "Model", *metric_columns]
            if not room_metrics.empty and set(required_columns).issubset(
                room_metrics.columns
            ):
                room_metrics["Hotel"] = (
                    room_metrics["Hotel"]
                    .astype(str)
                    .str.replace("_", " ", regex=False)
                    .str.title()
                )
                room_order = {
                    f"Room {letter}": index
                    for index, letter in enumerate(("A", "D", "E"))
                }
                model_order = {
                    name: index
                    for index, name in enumerate(
                        ("XGBoost", "Random Forest", "SARIMAX", "Prophet")
                    )
                }
                room_metrics["_room_order"] = (
                    room_metrics["Hotel"].map(room_order).fillna(99)
                )
                room_metrics["_model_order"] = (
                    room_metrics["Model"].map(model_order).fillna(99)
                )
                room_metrics = room_metrics.sort_values(
                    ["_room_order", "_model_order"]
                )
                display_metrics = (
                    room_metrics[["Hotel", "Model", *metric_columns]]
                    .rename(columns={"Hotel": "Room Type"})
                    .reset_index(drop=True)
                )
            else:
                display_metrics = pd.DataFrame()
        else:
            display_metrics = pd.DataFrame()

        if display_metrics.empty:
            st.info(
                "Tuned room type metrics are not available yet. Run train_ml_forecast.py for "
                "XGBoost and Random Forest, and forecast_room_types.py for SARIMAX and Prophet."
            )
        else:
            metrics_for_highlighting = display_metrics.copy()
            display_metrics = display_metrics.copy()
            display_metrics.loc[
                display_metrics.duplicated(subset=["Room Type"]), "Room Type"
            ] = ""

            def highlight_best_room_metric(values: pd.Series) -> list[str]:
                metric = values.name
                best_by_room = metrics_for_highlighting.groupby("Room Type")[
                    metric
                ].transform("min")
                return [
                    "background-color: #046c4e; color: white; font-weight: bold;"
                    if pd.notna(value) and value == best_by_room.iloc[index]
                    else ""
                    for index, value in enumerate(values)
                ]

            def highlight_room_group(row: pd.Series) -> list[str]:
                if row["Room Type"] != "":
                    return ["border-top: 2px solid #1f2937"] * len(row)
                return [""] * len(row)

            styled_room_metrics = (
                display_metrics.style
                .apply(highlight_best_room_metric, subset=metric_columns, axis=0)
                .apply(highlight_room_group, axis=1)
                .format({metric: "{:.4f}" for metric in metric_columns})
                .hide(axis="index")
                .set_table_attributes(
                    'style="width:100%; border-collapse:collapse;"'
                )
            )
            st.markdown(styled_room_metrics.to_html(), unsafe_allow_html=True)

    elif room_view_choice == "Optimization":
        st.title("Room Type Optimization")
        selected_room = st.selectbox(
            "Select Room Type", ["Room A", "Room D", "Room E"], key="room_opt_type"
        )
        room_letter = selected_room[-1].lower()
        room_key = f"room_{room_letter}"
        room_file_key = f"room_{room_letter}"
        room_file_key_upper = f"room_{room_letter.upper()}"

        selected_tuning_model = st.selectbox(
            "Select Model for Tuning Comparison",
            ["XGBoost", "Random Forest", "SARIMAX", "Prophet"],
            key="room_opt_tuning_model",
        )
        if selected_tuning_model in ("XGBoost", "Random Forest"):
            loss_model_key = {"XGBoost": "xgb", "Random Forest": "rf"}[selected_tuning_model]
            loss_curve_path = PROCESSED_DIR / f"loss_curve_{loss_model_key}_{room_file_key}.csv"
            if not loss_curve_path.is_file():
                loss_curve_path = PROCESSED_DIR / f"loss_curve_{loss_model_key}_{room_file_key_upper}.csv"
        else:
            loss_curve_path = CLASSICAL_DIR / "room_type_tuning_loss_curves.csv"

        if loss_curve_path.is_file():
            loss_curve = pd.read_csv(loss_curve_path)
            if selected_tuning_model in ("SARIMAX", "Prophet"):
                if {"key", "model"}.issubset(loss_curve.columns):
                    loss_curve = loss_curve[
                        (loss_curve["key"].astype(str).str.strip().str.lower() == room_key)
                        & (loss_curve["model"] == selected_tuning_model)
                    ].copy()
                if "Candidate Status" in loss_curve.columns and not loss_curve.empty:
                    succeeded = int((loss_curve["Candidate Status"] == "Complete").sum())
                    failed = int((loss_curve["Candidate Status"] == "Failed").sum())
                    if failed:
                        st.warning(
                            "Failed combinations were excluded from parameter selection. "
                            "See room_type_tuning_loss_curves.csv for their error details."
                        )
                loss_curve = loss_curve.rename(
                    columns={
                        "trial": "Iteration",
                        "Validation Loss": "Test Loss",
                    }
                )
            iteration_column = next(
                (column for column in ("Iteration", "Trial_Iteration", "trial")
                 if column in loss_curve.columns),
                None,
            )
            train_loss_column = next(
                (column for column in ("Train_Loss", "Train Loss")
                 if column in loss_curve.columns),
                None,
            )
            test_loss_column = next(
                (column for column in ("Test_Loss", "Test Loss", "Validation Loss")
                 if column in loss_curve.columns),
                None,
            )
            if selected_tuning_model in ("SARIMAX", "Prophet") and not loss_curve.empty:
                train_loss_column = None
            if loss_curve.empty:
                st.info(
                    f"Tuning trials are not available for {selected_room}. "
                    "Run forecast_room_types.py to create them."
                )
            elif (
                iteration_column
                and test_loss_column
                and loss_curve[test_loss_column].notna().any()
            ):
                rename_columns = {
                    iteration_column: "Iteration",
                    test_loss_column: "Test Loss",
                }
                if train_loss_column:
                    rename_columns[train_loss_column] = "Train Loss"
                loss_curve = loss_curve.rename(columns=rename_columns)
                value_columns = [
                    column
                    for column in ("Train Loss", "Test Loss")
                    if column in loss_curve.columns and loss_curve[column].notna().any()
                ]
                loss_curve_long = loss_curve.melt(
                    id_vars="Iteration",
                    value_vars=value_columns,
                    var_name="Loss Type",
                    value_name="Loss",
                )
                if selected_tuning_model in ("SARIMAX", "Prophet"):
                    loss_curve_long["Loss Type"] = loss_curve_long["Loss Type"].map({
                        "Train Loss": "Train MAE",
                        "Test Loss": "Validation MAE",
                    })
                fig_room_loss = px.line(
                    loss_curve_long,
                    x="Iteration",
                    y="Loss",
                    color="Loss Type",
                    markers=True,
                    labels={
                        "Iteration": "Iteration / Trial",
                        "Loss": "MAE" if selected_tuning_model in ("SARIMAX", "Prophet") else "MAE Loss",
                    },
                )
                fig_room_loss.update_layout(
                    plot_bgcolor="#ffffff",
                    paper_bgcolor="#ffffff",
                    font_color="#1f2937",
                    height=420,
                    margin=dict(l=10, r=10, t=30, b=10),
                )
                st.plotly_chart(fig_room_loss, width="stretch")
            else:
                st.info(
                    f"No successful trial loss values are available in {loss_curve_path.name}."
                )
        else:
            st.info(f"Loss curve is not available yet: {loss_curve_path.name}")

        st.subheader("Default vs Tuned Model Performance")
        st.caption("Lower is better; green cells mark the better result for each metric.")
        st.caption(
            "Tuned settings are selected by rolling validation MAE; these MAE, RMSE, "
            "and MASE values are measured on the held-out test period."
        )
        metric_columns = ["MAE", "RMSE", "MASE"]

        def normalize_room_metric_key(values: pd.Series) -> pd.Series:
            return (
                values.astype(str)
                .str.strip()
                .str.replace(" ", "_", regex=False)
                .str.lower()
            )

        room_metric_parts = []
        ml_comparison = data["metrics"].copy()
        required_metric_columns = {"Hotel", "Model", "Tuning Status", *metric_columns}
        if required_metric_columns.issubset(ml_comparison.columns):
            ml_comparison["_room_key"] = normalize_room_metric_key(ml_comparison["Hotel"])
            ml_comparison = ml_comparison[
                (ml_comparison["_room_key"] == room_key)
                & ml_comparison["Model"].isin(["Random Forest", "XGBoost"])
            ]
            room_metric_parts.append(ml_comparison)

        classical_room_metrics_path = CLASSICAL_DIR / "room_type_metrics.csv"
        if classical_room_metrics_path.is_file():
            classical_room_metrics = pd.read_csv(classical_room_metrics_path)
            if required_metric_columns.issubset(classical_room_metrics.columns):
                classical_room_metrics["_room_key"] = normalize_room_metric_key(
                    classical_room_metrics["Hotel"]
                )
                classical_room_metrics = classical_room_metrics[
                    (classical_room_metrics["_room_key"] == room_key)
                    & classical_room_metrics["Model"].isin(["SARIMAX", "Prophet"])
                ]
                room_metric_parts.append(classical_room_metrics)

        if room_metric_parts:
            room_model_metrics = pd.concat(room_metric_parts, ignore_index=True)
            room_model_metrics[metric_columns] = room_model_metrics[metric_columns].apply(
                pd.to_numeric, errors="coerce"
            )
        else:
            room_model_metrics = pd.DataFrame(
                columns=["Hotel", "Model", "Tuning Status", *metric_columns]
            )

        room_comparison_tables = {}
        for model_name in ("Random Forest", "XGBoost", "SARIMAX", "Prophet"):
            model_rows = room_model_metrics[room_model_metrics["Model"] == model_name]
            default_rows = model_rows[
                model_rows["Tuning Status"].isin(["Default Baseline", "Default"])
            ]
            tuned_rows = model_rows[model_rows["Tuning Status"] == "Tuned"]
            if not default_rows.empty and not tuned_rows.empty:
                room_comparison_tables[model_name] = pd.DataFrame(
                    [
                        {
                            "Status": "Default",
                            **{
                                metric: float(default_rows.iloc[0][metric])
                                for metric in metric_columns
                            },
                        },
                        {
                            "Status": "Tuned",
                            **{
                                metric: float(tuned_rows.iloc[0][metric])
                                for metric in metric_columns
                            },
                        },
                    ],
                    columns=["Status", *metric_columns],
                )

        def highlight_best_tuning_metric(values: pd.Series) -> list[str]:
            numeric_values = pd.to_numeric(values, errors="coerce")
            best_value = numeric_values.min()
            return [
                "background-color: #cce8d1"
                if pd.notna(value) and value == best_value else ""
                for value in numeric_values
            ]

        top_model_columns = st.columns(2)
        for model_name, column in zip(("Random Forest", "XGBoost"), top_model_columns):
            with column:
                st.markdown(f"**{model_name}**")
                if model_name in room_comparison_tables:
                    styled_table = room_comparison_tables[model_name].style.apply(
                        highlight_best_tuning_metric,
                        subset=metric_columns,
                        axis=0,
                    ).format({metric: "{:.4f}" for metric in metric_columns})
                    st.dataframe(styled_table, hide_index=True, width="stretch")
                else:
                    st.info("Default and tuned metrics are not available for this room.")

        bottom_model_columns = st.columns(2)
        for model_name, column in zip(("SARIMAX", "Prophet"), bottom_model_columns):
            with column:
                st.markdown(f"**{model_name}**")
                if model_name in room_comparison_tables:
                    styled_table = room_comparison_tables[model_name].style.apply(
                        highlight_best_tuning_metric,
                        subset=metric_columns,
                        axis=0,
                    ).format({metric: "{:.4f}" for metric in metric_columns})
                    st.dataframe(styled_table, hide_index=True, width="stretch")
                else:
                    st.info("Default and tuned metrics are not available for this room.")

        st.subheader("Hyperparameter Tuning")
        top_parameter_columns = st.columns(2)
        for column, model_label, model_key in zip(
            top_parameter_columns,
            ("XGBoost", "Random Forest"),
            ("xgb", "rf"),
        ):
            with column:
                params_path = best_params_path(model_key, room_key)
                st.markdown(f"**{model_label} optimal parameters**")
                if params_path.is_file():
                    try:
                        params = json.loads(params_path.read_text(encoding="utf-8"))
                        params_table = pd.DataFrame(
                            [
                                {
                                    "Hyperparameter": parameter,
                                    "Optimal Tuned Value": (
                                        json.dumps(value)
                                        if isinstance(value, (dict, list)) else value
                                    ),
                                }
                                for parameter, value in sorted(params.items())
                            ],
                            columns=["Hyperparameter", "Optimal Tuned Value"],
                        )
                        params_table["Optimal Tuned Value"] = (
                            params_table["Optimal Tuned Value"].astype(str)
                        )
                        st.dataframe(
                            params_table,
                            hide_index=True,
                            width="stretch",
                            key=f"room_params_{model_key}_{room_key}",
                        )
                    except (OSError, json.JSONDecodeError, AttributeError, TypeError) as exc:
                        st.info(f"Could not read {params_path.name}: {exc}")
                else:
                    st.info(f"Tuned parameters are not available: {params_path.name}")

        tuned_classical_params = {}
        if classical_room_metrics_path.is_file():
            classical_params_rows = pd.read_csv(classical_room_metrics_path)
            if {"Hotel", "Model", "Tuning Status", "Parameters"}.issubset(
                classical_params_rows.columns
            ):
                classical_params_rows["_room_key"] = normalize_room_metric_key(
                    classical_params_rows["Hotel"]
                )
                classical_params_rows = classical_params_rows[
                    (classical_params_rows["_room_key"] == room_key)
                    & (classical_params_rows["Tuning Status"] == "Tuned")
                    & classical_params_rows["Model"].isin(["SARIMAX", "Prophet"])
                ]
                for _, parameter_row in classical_params_rows.iterrows():
                    try:
                        tuned_classical_params[parameter_row["Model"]] = json.loads(
                            parameter_row["Parameters"]
                        )
                    except (json.JSONDecodeError, TypeError):
                        tuned_classical_params[parameter_row["Model"]] = {}

        bottom_parameter_columns = st.columns(2)
        for column, model_label in zip(
            bottom_parameter_columns, ("SARIMAX", "Prophet")
        ):
            with column:
                st.markdown(f"**{model_label} optimal parameters**")
                params = tuned_classical_params.get(model_label, {})
                if params:
                    params_table = pd.DataFrame(
                        [
                            {
                                "Hyperparameter": parameter,
                                "Optimal Tuned Value": (
                                    json.dumps(value)
                                    if isinstance(value, (dict, list)) else value
                                ),
                            }
                            for parameter, value in params.items()
                        ],
                        columns=["Hyperparameter", "Optimal Tuned Value"],
                    )
                    params_table["Optimal Tuned Value"] = (
                        params_table["Optimal Tuned Value"].astype(str)
                    )
                    st.dataframe(params_table, hide_index=True, width="stretch")
                else:
                    st.info("Tuned parameters are not available for this room.")

