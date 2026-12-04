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

    # Classical results are long-form (one row per date and model); pivot them
    # into columns so they can share the dashboard's weekly chart.
    classical_forecasts = pd.read_csv(CLASSICAL_DIR / "forecasts.csv", parse_dates=["date"])
    classical_forecasts = classical_forecasts.pivot(
        index=["key", "date"], columns="model", values="yhat"
    ).reset_index().rename(columns={"key": "hotel_key", "date": "Date"})
    classical_forecasts.columns.name = None
    classical_interpretation = {}
    for key in ("city", "resort", "all"):
        coefficient_path = CLASSICAL_DIR / f"sarimax_fourier_{key}.csv"
        component_path = CLASSICAL_DIR / f"prophet_components_{key}.csv"
        classical_interpretation[key] = {
            "sarimax": pd.read_csv(coefficient_path) if coefficient_path.is_file() else pd.DataFrame(),
            "prophet": pd.read_csv(component_path, parse_dates=["date"]) if component_path.is_file() else pd.DataFrame(),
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
st.title("Demand Forecast & Decision Support")

# Control Panel
ctrl_col1, ctrl_col2 = st.columns(2)
with ctrl_col1:
    hotel_choice = st.radio("Select Hotel View", ["City", "Resort", "All"], horizontal=True)
with ctrl_col2:
    model_choice = st.selectbox(
        "Select Forecast Model", 
        ["Random Forest", "XGBoost", "Seasonal Naive (weekly)", "SARIMAX", "Prophet", "All Models"]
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
    "Seasonal Naive (weekly)": "Seasonal Naive (weekly)",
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
    line=dict(color="white")
))

# Plot: Forecast Line(s)
if model_choice == "All Models":
    models_to_plot = {
        "Random Forest": {"column": "pred_rf", "color": "#00d2b4"},
        "XGBoost": {"column": "pred_xgboost", "color": "#ff6b6b"},
        "Seasonal Naive (weekly)": {"column": "Seasonal Naive (weekly)", "color": "#5dade2"},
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
            line=dict(color=model["color"], dash="dash"),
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
        line=dict(color="#00d2b4", dash="dash"),
        hovertemplate="<b>Week:</b> %{x}<br><b>Forecast:</b> %{y:.0f} bookings<br><br>%{customdata}<extra></extra>",
        customdata=pred_weekly["Recommendation"]
    ))

# Chart Styling
fig_forecast.update_layout(
    plot_bgcolor="#162127", 
    paper_bgcolor="#162127", 
    font_color="white",
    legend=dict(font=dict(color="#FFFFFF")),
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
    st.markdown("#### Before vs. After: Compare forecast models")
    hotel_metrics = data["metrics"][data["metrics"]["Hotel"] == hotel_choice]
    if "Tuning Status" in hotel_metrics.columns:
        status_order = {"Default Baseline": 0, "Tuned": 1, "Classical": 2}
        hotel_metrics = hotel_metrics.assign(
            _status_order=hotel_metrics["Tuning Status"].map(status_order).fillna(3)
        ).sort_values(["Model", "_status_order"]).drop(columns="_status_order")
    st.dataframe(hotel_metrics, hide_index=True, width="stretch")

    
    with st.expander("View Model Optimization & Feature Importance 🛠️"):
        st.markdown("### Hyperparameter Tuning")
        for model_label, model_key in (("XGBoost", "xgb"), ("Random Forest", "rf")):
            params_path = PROCESSED_DIR / f"best_params_{model_key}_{hotel_key}.json"
            st.markdown(f"**{model_label} optimal parameters**")
            if params_path.is_file():
                try:
                    st.json(json.loads(params_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError) as exc:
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
            st.markdown("**Additional seasonal feature:** `Fourier K=3` (yearly pattern)")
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
                fig_xgb.update_layout(plot_bgcolor="#162127", paper_bgcolor="#162127", font_color="white", height=300, margin=dict(l=0, r=0, t=0, b=0))
                fig_xgb.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_xgb, width="stretch")

        # Random Forest Chart
        rf_imp_path = PROCESSED_DIR / f"feature_importance_rf_{hotel_key}.csv"
        if os.path.exists(rf_imp_path):
            df_rf = pd.read_csv(rf_imp_path).head(10)
            with imp_col2:
                st.markdown("**Random Forest**")
                fig_rf = px.bar(df_rf, x="Importance", y="Feature", orientation='h')
                fig_rf.update_layout(plot_bgcolor="#162127", paper_bgcolor="#162127", font_color="white", height=300, margin=dict(l=0, r=0, t=0, b=0))
                fig_rf.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_rf, width="stretch")

with row1_col2:
    st.markdown("#### Staffing plan, next 4 weeks")
    st.caption(" front-desk per 600 bookings, 1 housekeeper per 75 room-nights.")
    st.dataframe(data["staffing_plan"], hide_index=True, width="stretch")

    with st.expander("View Classical Model Interpretation 📈"):
        classical_actuals = pd.read_csv(CLASSICAL_DIR / "forecasts.csv", parse_dates=["date"])
        naive = classical_actuals[
            (classical_actuals["key"] == hotel_key)
            & (classical_actuals["model"] == "Seasonal Naive (weekly)")
        ]
        if not naive.empty:
            st.markdown("**Weekly Seasonal Naive: actual vs. lag-7 forecast**")
            fig_naive = px.scatter(
                naive, x="y_true", y="yhat",
                labels={"y_true": "Actual bookings/day", "yhat": "7-day-lag forecast"},
            )
            upper = max(naive["y_true"].max(), naive["yhat"].max())
            fig_naive.add_shape(type="line", x0=0, y0=0, x1=upper, y1=upper,
                                line=dict(dash="dash", color="gray"))
            fig_naive.update_layout(plot_bgcolor="#162127", paper_bgcolor="#162127",
                                    font_color="white", height=300)
            st.plotly_chart(fig_naive, width="stretch")

        interpretation = data["classical_interpretation"][hotel_key]
        coefficients = interpretation["sarimax"]
        prophet_parts = interpretation["prophet"]
        st.markdown("**SARIMAX yearly Fourier coefficients**")
        if not coefficients.empty:
            fig_coef = px.bar(
                coefficients, x="coefficient", y="term", orientation="h",
                error_x=coefficients["upper"] - coefficients["coefficient"],
                error_x_minus=coefficients["coefficient"] - coefficients["lower"],
                labels={"coefficient": "Estimated effect", "term": "Fourier term"},
            )
            fig_coef.update_layout(plot_bgcolor="#162127", paper_bgcolor="#162127",
                                   font_color="white", height=300)
            st.plotly_chart(fig_coef, width="stretch")
        else:
            st.info("Run forecast_classical.py to save SARIMAX coefficients.")

        st.markdown("**Prophet trend and weekly components**")
        if not prophet_parts.empty:
            fig_parts = px.line(
                prophet_parts, x="date", y=["trend", "weekly"],
                labels={"date": "Date", "value": "Bookings", "variable": "Component"},
            )
            fig_parts.update_layout(plot_bgcolor="#162127", paper_bgcolor="#162127",
                                   font_color="white", height=300)
            st.plotly_chart(fig_parts, width="stretch")
        else:
            st.info("Run forecast_classical.py to save Prophet components.")

row2_col1, row2_col2 = st.columns(2)

# Common chart layout settings
chart_layout = dict(
    plot_bgcolor="#162127", 
    paper_bgcolor="#162127", 
    font_color="white", 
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
