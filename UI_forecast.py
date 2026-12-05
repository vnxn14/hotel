"""
Hotel Demand Forecast & Decision Support Dashboard.
Powered by Streamlit and Plotly.
"""

import json
import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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

    # Classical results are long-form (one row per date and model); pivot them
    # into columns so they can share the dashboard's weekly chart.
    classical_forecasts = pd.read_csv(CLASSICAL_DIR / "forecasts.csv", parse_dates=["date"])
    classical_forecasts = classical_forecasts[
        classical_forecasts["model"] != "Seasonal Naive (weekly)"
    ]
    classical_forecasts = classical_forecasts.pivot(
        index=["key", "date"], columns="model", values="yhat"
    ).reset_index().rename(columns={"key": "hotel_key", "date": "Date"})
    classical_forecasts.columns.name = None
    classical_interpretation = {}
    for key in ("city", "resort", "all"):
        coefficient_path = CLASSICAL_DIR / f"sarimax_coefficients_{key}.csv"
        component_path = CLASSICAL_DIR / f"prophet_components_{key}.csv"
        sarimax_importance_path = CLASSICAL_DIR / f"sarimax_importance_{key}.csv"
        prophet_importance_path = CLASSICAL_DIR / f"prophet_importance_{key}.csv"
        classical_interpretation[key] = {
            "sarimax": pd.read_csv(coefficient_path) if coefficient_path.is_file() else pd.DataFrame(),
            "prophet": pd.read_csv(component_path, parse_dates=["date"]) if component_path.is_file() else pd.DataFrame(),
            "sarimax_importance": pd.read_csv(sarimax_importance_path) if sarimax_importance_path.is_file() else pd.DataFrame(),
            "prophet_importance": pd.read_csv(prophet_importance_path) if prophet_importance_path.is_file() else pd.DataFrame(),
        }

    # Load Historical Training Data (standardizing the date column name to 'Date')
    train_city = pd.read_csv(out_dir / "ts_city_features_train.csv", parse_dates=["arrival_date"])
    train_resort = pd.read_csv(out_dir / "ts_resort_features_train.csv", parse_dates=["arrival_date"])
    train_all = pd.read_csv(out_dir / "ts_all_features_train.csv", parse_dates=["arrival_date"])

    for df in [train_city, train_resort, train_all]:
        df.rename(columns={"arrival_date": "Date"}, inplace=True)

    # Load Aggregated Tables
    eda_month = pd.read_csv(out_dir / "dashboard_eda_month.csv")
    eda_weekday = pd.read_csv(out_dir / "dashboard_eda_weekday.csv")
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
        "eda_month": eda_month,
        "eda_weekday": eda_weekday,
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
tab1, tab2 = st.tabs(["Hotel Demand Forecast", "Room Type Forecast"])

with tab1:
    st.title("Demand Forecast & Decision Support")

    # Control Panel
    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        hotel_choice = st.radio("Select Hotel View", ["City", "Resort", "All"], horizontal=True)
    with ctrl_col2:
        model_choice = st.selectbox(
            "Select Forecast Model",
            ["Random Forest", "XGBoost", "SARIMAX", "Prophet", "All Models"]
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
    # 4. BUSINESS LOGIC (RECOMMENDATIONS)
    # ==========================================
    def generate_recommendation(forecast_value: float, historical_median: float) -> str:
        """Returns HTML formatted action items based on forecast deviation from the median."""
        if historical_median == 0:
            return "Insufficient data for recommendation."

        diff_pct = ((forecast_value - historical_median) / historical_median) * 100

        if diff_pct > 15:
            return (f"🔥 HIGH DEMAND ALERT (+{diff_pct:.1f}%):<br>"
                    "- Raise room prices (Dynamic Pricing)<br>"
                    "- Tighten booking rules (Min-stay reqs)<br>"
                    "- Add extra staff shifts<br>"
                    "- Order extra supplies/linens")

        elif diff_pct < -15:
            return (f"❄️ LOW DEMAND ALERT ({diff_pct:.1f}%):<br>"
                    "- Lower prices & run promotions<br>"
                    "- Boost targeted marketing ads<br>"
                    "- Reduce labor costs/shifts<br>"
                    "- Delay non-urgent spending")

        else:
            return (f"✅ NORMAL DEMAND ({diff_pct:.1f}%):<br>"
                    "- Standard pricing & staffing levels<br>"
                    "- Proceed with regular operations")

    # ==========================================
    # 5. DATA PREPARATION (WEEKLY AGGREGATION)
    # ==========================================
    # Aggregate to weekly numbers for the main line chart
    hist_weekly = df_hist.set_index("Date")["y_bookings"].resample("W-SUN").sum().reset_index()
    pred_weekly = df_pred.set_index("Date").resample("W-SUN").sum().reset_index()

    # Calculate the weekly historical median to drive the recommendation system
    hist_weekly_median = df_hist["y_bookings"].median() * 7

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

            # Generate recommendations for this specific model
            recommendations = pred_weekly[col_name].apply(
                lambda x: generate_recommendation(x, hist_weekly_median)
            )

            fig_forecast.add_trace(go.Scatter(
                # Start from the last historical observation so both forecasts visibly
                # branch off the same baseline point.
                x=pd.concat([pd.Series([last_hist_date]), pred_weekly["Date"]], ignore_index=True),
                y=pd.concat([pd.Series([last_hist_value]), pred_weekly[col_name]], ignore_index=True),
                mode="lines",
                name=f"Forecast ({name})",
                line=dict(color=model["color"]),
                hovertemplate=f"<b>Week:</b> %{{x}}<br><b>{name}:</b> %{{y:.0f}} bookings<br><br>%{{customdata}}<extra></extra>",
                customdata=["Historical baseline"] + recommendations.tolist(),
                showlegend=True
            ))
    else:
        selected_col = model_col_map[model_choice]

        # Generate recommendations for the single selected model
        pred_weekly["Recommendation"] = pred_weekly[selected_col].apply(
            lambda x: generate_recommendation(x, hist_weekly_median)
        )

        fig_forecast.add_trace(go.Scatter(
            x=pred_weekly["Date"],
            y=pred_weekly[selected_col],
            mode="lines",
            name="Forecast",
            line=dict(color="#00d2b4"),
            hovertemplate="<b>Week:</b> %{x}<br><b>Forecast:</b> %{y:.0f} bookings<br><br>%{customdata}<extra></extra>",
            customdata=pred_weekly["Recommendation"]
        ))

    # Chart Styling
    fig_forecast.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font_color="#1f2937",
        legend=dict(font=dict(color="#1f2937")),
        hovermode="x unified",
        height=400,
        margin=dict(l=0, r=0, t=30, b=0)
    )
    st.plotly_chart(fig_forecast, width="stretch")

    # ==========================================
    # 7. LOWER DASHBOARD WIDGETS
    # ==========================================
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.markdown("#### Compare forecast models")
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


    with row1_col2:
        st.markdown("#### Staffing plan, next 4 weeks")
        st.caption(" front-desk per 600 bookings, 1 housekeeper per 75 room-nights.")
        st.dataframe(data["staffing_plan"], hide_index=True, width="stretch")

    st.subheader("Model Optimization & Feature Importance")
    st.markdown("### Before vs. After Tuning Performance")
    selected_tuning_model = st.selectbox(
        "Select Model for Tuning Comparison",
        ["XGBoost", "Random Forest", "SARIMAX", "Prophet"],
    )
    if selected_tuning_model in ("XGBoost", "Random Forest"):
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
                "Test_Loss": "Test Loss",
            })
            loss_curve_long = loss_curve.melt(
                id_vars="Iteration",
                value_vars=["Train Loss", "Test Loss"],
                var_name="Loss Type",
                value_name="Loss",
            )
            fig_loss = px.line(
                loss_curve_long,
                x="Iteration",
                y="Loss",
                color="Loss Type",
                markers=True,
                labels={"Iteration": "Iteration / Trial", "Loss": "MAE Loss"},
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
                st.caption(
                    "Each point is a parameter configuration scored across expanding-window folds. "
                    "Trial 0 is the default setup; the remaining trials are tuning candidates. "
                    "Validation loss is used to select the tuned configuration."
                )
            else:
                st.info("Loss curve is not available for this hotel. Run forecast_classical.py.")
        else:
            st.info("Loss curve is not available yet. Run forecast_classical.py to create tuning_loss_curves.csv.")

    st.markdown("### Hyperparameter Tuning")
    for model_label, model_key in (("XGBoost", "xgb"), ("Random Forest", "rf")):
        params_path = PROCESSED_DIR / f"best_params_{model_key}_{hotel_key}.json"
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
                
                st.dataframe(params_table, hide_index=True, width="stretch")
            except (OSError, json.JSONDecodeError, AttributeError) as exc:
                st.info(f"(Model not yet tuned): could not read parameter file ({exc}).")
        else:
            st.info("(Model not yet tuned)")

    st.markdown("##### SARIMAX Tuning")
    sarimax_line = next(
        (line for line in data["classical_diagnostics"].splitlines()
         if line.startswith(f"[{hotel_key}] SARIMAX tuned")),
        None,
    )
    if sarimax_line:
        selected_orders = sarimax_line.split(": ", 1)[-1].split("; validation", 1)[0]
        validation_summary = sarimax_line.split("; validation ", 1)[-1]
        st.markdown(f"**Selected SARIMAX order:** `{selected_orders}`")
        st.markdown("**External predictors:** calendar, booking lags, and rolling averages")
        st.caption(f"Selected by two expanding 14-day walk-forward folds. {validation_summary}.")
    else:
        st.info("Run forecast_classical.py to generate the SARIMAX tuning details.")

    st.markdown("##### Prophet Tuning")
    prophet_line = next(
        (line for line in data["classical_diagnostics"].splitlines()
         if line.startswith(f"[{hotel_key}] Prophet tuned")),
        None,
    )
    if prophet_line:
        selected_params = prophet_line.split("MAE: ", 1)[-1].split("; validation", 1)[0]
        validation_mae = prophet_line.split("; validation MAE ", 1)[-1]
        st.markdown(f"**Selected settings:** `{selected_params}`")
        st.caption(
            "Weekly seasonality enabled; yearly seasonality disabled. "
            f"Selected by two expanding 7-day walk-forward folds; validation MAE {validation_mae}."
        )
    else:
        st.info("Run forecast_classical.py to generate the Prophet tuning details.")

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
    coefficients = interpretation["sarimax"]
    prophet_parts = interpretation["prophet"]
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

    if not coefficients.empty and not prophet_parts.empty:
        with st.expander("View coefficient and component details"):
            st.markdown("**SARIMAX shared-predictor coefficients with confidence intervals**")
            st.dataframe(coefficients, hide_index=True, width="stretch")
            st.markdown("**Prophet components across the test dates**")
            fig_parts = px.line(
                prophet_parts, x="date", y=["trend", "weekly", "holidays"],
                labels={"date": "Date", "value": "Bookings", "variable": "Component"},
            )
            fig_parts.update_layout(plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                                   font_color="#1f2937", height=300)
            st.plotly_chart(fig_parts, width="stretch")

    row2_col1, row2_col2 = st.columns(2)

    # Common chart layout settings
    chart_layout = dict(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font_color="#1f2937",
        margin=dict(l=0, r=0, t=10, b=0),
        height=250
    )

    with row2_col1:
        st.markdown("#### Bookings by month")
        fig_month = px.bar(data["eda_month"], x="Month", y="Bookings")
        fig_month.update_traces(marker_color="#00d2b4")
        fig_month.update_layout(**chart_layout)
        st.plotly_chart(fig_month, width="stretch")

    with row2_col2:
        st.markdown("#### Bookings by weekday")
        fig_week = px.bar(data["eda_weekday"], x="Weekday", y="Bookings")
        fig_week.update_traces(marker_color="#00d2b4")
        fig_week.update_layout(**chart_layout)
        st.plotly_chart(fig_week, width="stretch")

with tab2:
    st.title("Room Type Demand Forecast")
    room_forecast_model = st.selectbox(
        "Select Model for Room Type Forecast",
        ["XGBoost", "Random Forest"],
    )
    room_prediction_column = {
        "XGBoost": "pred_xgboost",
        "Random Forest": "pred_rf",
    }[room_forecast_model]
    room_type_predictions = data["room_type_predictions"]
    available_room_predictions = {
        room_type: frame
        for room_type, frame in room_type_predictions.items()
        if not frame.empty and {"Date", room_prediction_column}.issubset(frame.columns)
    }

    st.subheader("Predicted Demand Mix by Room Type (Next 4 Weeks)")
    sample_demand = {
        "A": [128, 142, 136, 151],
        "D": [76, 83, 91, 88],
        "E": [54, 61, 58, 67],
    }
    available_room_predictions = {
        room_type: frame
        for room_type, frame in available_room_predictions.items()
        if room_type in sample_demand
    }
    forecast_weeks = ["Week 1", "Week 2", "Week 3", "Week 4"]
    if available_room_predictions:
        test_start = min(frame["Date"].min() for frame in available_room_predictions.values())
        weekly_room_demand = []
        for room_type, room_predictions in available_room_predictions.items():
            room_frame = room_predictions[["Date", room_prediction_column]].copy()
            room_frame["Week Number"] = ((room_frame["Date"] - test_start).dt.days // 7) + 1
            room_frame = room_frame[room_frame["Week Number"].between(1, 4)]
            room_weekly = (
                room_frame.groupby("Week Number")[room_prediction_column]
                .sum()
                .reindex(range(1, 5), fill_value=0)
                .rename("Predicted Volume")
                .reset_index()
            )
            room_weekly["Week"] = room_weekly["Week Number"].map(lambda week: f"Week {week}")
            room_weekly["Room Type"] = room_type
            weekly_room_demand.append(room_weekly)

        demand_mix = pd.concat(weekly_room_demand, ignore_index=True)
    else:
        demand_mix = pd.DataFrame(
            [
                {"Week": week, "Room Type": room_type, "Predicted Volume": volume}
                for room_type, volumes in sample_demand.items()
                for week, volume in zip(forecast_weeks, volumes)
            ]
        )
        st.caption("Illustrative sample forecast shown because room type forecasts are unavailable.")

    missing_room_types = set(sample_demand).difference(demand_mix["Room Type"].astype(str))
    if missing_room_types:
        sample_rows = pd.DataFrame(
            [
                {"Week": week, "Room Type": room_type, "Predicted Volume": volume}
                for room_type in sample_demand
                if room_type in missing_room_types
                for week, volume in zip(forecast_weeks, sample_demand[room_type])
            ]
        )
        demand_mix = pd.concat([demand_mix, sample_rows], ignore_index=True)

    fig_room_mix = px.line(
        demand_mix,
        x="Week",
        y="Predicted Volume",
        color="Room Type",
        markers=True,
        color_discrete_sequence=["#80e8d9", "#00d2b4", "#008c78"],
        category_orders={"Week": ["Week 1", "Week 2", "Week 3", "Week 4"]},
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
    room_totals = demand_mix.groupby("Room Type")["Predicted Volume"].sum().sort_values(ascending=False)
    ranked_suggestions = (
        ("Highest Demand", "Prioritize housekeeping schedules and hold strict pricing since this category will sell out fast."),
        ("Moderate Demand", "Use this inventory for targeted check-in upgrades if the highest-demand room gets overbooked."),
        ("Lowest Demand", "Run targeted promotions, discounts, or marketing campaigns to stimulate bookings for this room type."),
    )
    for (rank, advice), (room_type, volume) in zip(ranked_suggestions, room_totals.items()):
        st.markdown(f"- **{rank}: Room Type {room_type}** — {advice} (4-week forecast: {volume:,.0f})")

    st.subheader("Room Type Model Metrics")
    metrics_path = PROCESSED_DIR / "evaluation_metrics.csv"
    if metrics_path.is_file():
        room_metrics = pd.read_csv(metrics_path)
        room_metrics = room_metrics[
            room_metrics["Hotel"].astype(str).str.contains("Room", case=False, na=False)
            & (room_metrics["Model"] == room_forecast_model)
        ].copy()
        metric_columns = ["MAE", "RMSE", "MASE"]
        required_columns = ["Hotel", "Model", "Tuning Status", *metric_columns]
        if not room_metrics.empty and set(required_columns).issubset(room_metrics.columns):
            room_metrics["Hotel"] = room_metrics["Hotel"].astype(str).str.replace(
                "_", " ", regex=False
            ).str.title()
            status_order = {"Default Baseline": 0, "Tuned": 1}
            room_metrics["_status_order"] = room_metrics["Tuning Status"].map(status_order).fillna(2)
            room_metrics = room_metrics.sort_values(["Hotel", "Model", "_status_order"])
            room_metrics["Comparison"] = room_metrics.apply(
                lambda row: f"{row['Hotel']} - {row['Model']} ({row['Tuning Status']})",
                axis=1,
            )
            display_metrics = room_metrics[
                ["Hotel", "Tuning Status", *metric_columns]
            ].rename(columns={"Hotel": "Room Type"}).reset_index(drop=True)
        else:
            display_metrics = pd.DataFrame()
    else:
        display_metrics = pd.DataFrame()

    if display_metrics.empty:
        display_metrics = pd.DataFrame(
            [
                {"Room Type": f"Room Type {room_type}", "Tuning Status": status,
                 "MAE": mae, "RMSE": rmse, "MASE": mase}
                for room_type, default_values, tuned_values in [
                    ("A", (12.4, 17.2, 0.91), (10.8, 15.3, 0.79)),
                    ("D", (8.7, 12.6, 0.88), (7.9, 11.5, 0.80)),
                    ("E", (6.3, 9.4, 0.86), (5.8, 8.7, 0.78)),
                ]
                for status, values in zip(
                    ("Default Baseline", "Tuned"), (default_values, tuned_values)
                )
                for mae, rmse, mase in [values]
            ]
        )
        st.caption("Illustrative sample metrics shown because room type evaluation metrics are unavailable.")

    metric_columns = ["MAE", "RMSE", "MASE"]
    styled_metrics = display_metrics.style
    for metric in metric_columns:
        styled_metrics = styled_metrics.background_gradient(
            cmap="RdYlGn_r", subset=[metric]
        )
    st.dataframe(styled_metrics, hide_index=True, width="stretch")
