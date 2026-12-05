"""Main navigation for the Hotel Booking Analytics and Decision Support System."""
from pathlib import Path
import runpy
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
FORECAST_UI = BASE_DIR / "UI_forecast.py"
BASE_DATA = BASE_DIR / "processed_data" / "0_base_clean.csv"

st.set_page_config(
    page_title="Hotel Booking Analytics and Decision Support System",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("Hotel Booking Analytics and Decision Support System")
st.caption("Explore the booking data, then open a task tab to review its predictions and insights.")

overview_tab, cancellation_tab, segmentation_tab, forecasting_tab = st.tabs(
    ["Dataset Overview", "Cancellation risk", "Guest & booking segmentation", "Forecasting"]
)


@st.cache_data
def load_base_data() -> pd.DataFrame:
    """Load the shared cleaned booking table used by all project branches."""
    frame = pd.read_csv(BASE_DATA, parse_dates=["arrival_date"])
    return frame


with overview_tab:
    st.header("Dataset Overview")
    st.write(
        "This system uses hotel reservation records to study cancellation risk, "
        "guest and booking segments, and daily booking demand."
    )

    if not BASE_DATA.is_file():
        st.warning("Cleaned data is missing. Run `shared_preprocessing.py` to create `processed_data/0_base_clean.csv`.")
    else:
        df = load_base_data()
        total_bookings = len(df)
        date_min, date_max = df["arrival_date"].min(), df["arrival_date"].max()
        hotel_count = df["hotel"].nunique()
        cancel_rate = df["is_canceled"].mean() * 100

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Booking records", f"{total_bookings:,}")
        kpi2.metric("Arrival date coverage", f"{(date_max - date_min).days + 1:,} days")
        kpi3.metric("Hotel types", str(hotel_count))
        kpi4.metric("Cancellation rate", f"{cancel_rate:.1f}%")
        st.caption(f"Arrival dates: {date_min:%d %b %Y} – {date_max:%d %b %Y}")

        left_chart, right_chart = st.columns(2)
        with left_chart:
            st.subheader("Where bookings go")
            hotel_mix = df["hotel"].value_counts().rename_axis("Hotel").reset_index(name="Bookings")
            fig_mix = px.pie(
                hotel_mix, names="Hotel", values="Bookings", hole=0.58,
                color="Hotel", color_discrete_map={"City Hotel": "#22c3a6", "Resort Hotel": "#f4a261"},
            )
            fig_mix.update_traces(textposition="inside", textinfo="percent+label")
            fig_mix.update_layout(
                showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", font_color="#1f2937", height=340,
            )
            st.plotly_chart(fig_mix, width="stretch")

        with right_chart:
            st.subheader("When guests arrive")
            weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            month_order = ["January", "February", "March", "April", "May", "June",
                           "July", "August", "September", "October", "November", "December"]
            heat = pd.crosstab(df["arrival_date_month"], df["arrival_date"].dt.day_name())
            heat = heat.reindex(index=month_order, columns=weekday_order, fill_value=0)
            fig_heat = px.imshow(
                heat, labels={"x": "Weekday", "y": "Arrival month", "color": "Booking records"},
                x=weekday_order, y=month_order, color_continuous_scale="Tealgrn", aspect="auto",
            )
            fig_heat.update_layout(
                margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1f2937", height=340,
            )
            st.plotly_chart(fig_heat, width="stretch")
            st.caption("Darker cells indicate more arrival records across the full date range.")

        st.divider()
        st.subheader("Explore the data behind each task")
        cancel_eda, segment_eda, forecast_eda = st.tabs(
            ["Cancellation EDA", "Segmentation EDA", "Forecasting EDA"]
        )

        with cancel_eda:
            st.caption("These charts show associations in the cleaned booking records; they do not prove causes.")
            c1, c2 = st.columns(2)
            with c1:
                lead_view = df.loc[df["lead_time"].le(365)].copy()
                lead_view["Cancellation"] = lead_view["is_canceled"].map({0: "Not canceled", 1: "Canceled"})
                fig_lead = px.box(
                    lead_view, x="Cancellation", y="lead_time", color="Cancellation",
                    color_discrete_map={"Not canceled": "#22c3a6", "Canceled": "#f4a261"},
                    labels={"lead_time": "Days between booking and arrival"},
                    title="Lead time by cancellation status (up to 365 days)",
                )
                fig_lead.update_layout(showlegend=False, height=360)
                st.plotly_chart(fig_lead, width="stretch")
            with c2:
                deposit_rates = df.groupby("deposit_type", observed=True)["is_canceled"].mean().mul(100)
                fig_deposit = px.bar(
                    deposit_rates.rename("Cancellation rate").reset_index(),
                    x="deposit_type", y="Cancellation rate", color="deposit_type",
                    labels={"deposit_type": "Deposit type", "Cancellation rate": "Canceled records (%)"},
                    title="Cancellation rate by deposit type",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_deposit.update_layout(showlegend=False, height=360, yaxis_range=[0, 100])
                st.plotly_chart(fig_deposit, width="stretch")

            request_rates = df.groupby("total_of_special_requests", observed=True)["is_canceled"].agg(
                cancellation_rate="mean", records="size"
            ).reset_index()
            request_rates["cancellation_rate"] *= 100
            fig_requests = px.bar(
                request_rates, x="total_of_special_requests", y="cancellation_rate",
                hover_data={"records": True},
                labels={"total_of_special_requests": "Number of special requests",
                        "cancellation_rate": "Canceled records (%)"},
                title="Cancellation rate by number of special requests",
                color="cancellation_rate", color_continuous_scale="Tealgrn",
            )
            fig_requests.update_layout(height=340)
            st.plotly_chart(fig_requests, width="stretch")

        with segment_eda:
            st.caption("These views show how booking and guest characteristics vary across records.")
            scatter_data = df[["lead_time", "adr", "hotel", "market_segment"]].sample(
                n=min(5000, len(df)), random_state=42
            )
            fig_value = px.scatter(
                scatter_data, x="lead_time", y="adr", color="hotel", symbol="market_segment",
                opacity=0.45, labels={"lead_time": "Lead time (days)", "adr": "Average daily rate"},
                title="Booking value vs. planning time (sample of up to 5,000 records)",
            )
            fig_value.update_layout(height=430)
            st.plotly_chart(fig_value, width="stretch")

            stay_counts = df.groupby(
                ["stays_in_week_nights", "stays_in_weekend_nights"], observed=True
            ).size().reset_index(name="Bookings")
            stay_counts = stay_counts[
                (stay_counts["stays_in_week_nights"] <= 14)
                & (stay_counts["stays_in_weekend_nights"] <= 6)
            ]
            fig_stays = px.scatter(
                stay_counts, x="stays_in_week_nights", y="stays_in_weekend_nights",
                size="Bookings", color="Bookings", size_max=35,
                labels={"stays_in_week_nights": "Week nights", "stays_in_weekend_nights": "Weekend nights"},
                title="Stay patterns (up to 14 week nights and 6 weekend nights)",
                color_continuous_scale="Tealgrn",
            )
            fig_stays.update_layout(height=400)
            st.plotly_chart(fig_stays, width="stretch")

            guest_groups = pd.Series("Group / other", index=df.index)
            guest_groups.loc[df["total_guests"].eq(1)] = "Solo"
            guest_groups.loc[
                df["adults"].eq(2) & df["children"].eq(0) & df["babies"].eq(0)
            ] = "Two adults"
            guest_groups.loc[(df["children"] + df["babies"]).gt(0)] = "Family with children"
            guest_mix = guest_groups.value_counts().rename_axis("Guest group").reset_index(name="Records")
            fig_guests = px.pie(
                guest_mix, names="Guest group", values="Records", hole=0.5,
                title="Guest composition", color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_guests.update_layout(height=360)
            st.plotly_chart(fig_guests, width="stretch")

        with forecast_eda:
            st.caption("Monthly summaries show seasonality and co-movement; the price chart is descriptive, not causal.")
            monthly = df.assign(month=df["arrival_date"].dt.to_period("M").dt.to_timestamp())
            monthly_hotel = monthly.groupby(["month", "hotel"], observed=True).agg(
                bookings=("hotel", "size"), average_adr=("adr", "mean")
            ).reset_index()
            fig_season = px.line(
                monthly_hotel, x="month", y="bookings", color="hotel", markers=True,
                labels={"month": "Arrival month", "bookings": "Booking records"},
                title="Monthly arrivals by hotel type",
                color_discrete_map={"City Hotel": "#22c3a6", "Resort Hotel": "#f4a261"},
            )
            fig_season.update_layout(height=390)
            st.plotly_chart(fig_season, width="stretch")

            monthly_total = monthly.groupby("month", observed=True).agg(
                bookings=("hotel", "size"), average_adr=("adr", "mean")
            ).reset_index()
            fig_price = make_subplots(specs=[[{"secondary_y": True}]])
            fig_price.add_trace(
                go.Bar(x=monthly_total["month"], y=monthly_total["bookings"], name="Booking records",
                       marker_color="#22c3a6"), secondary_y=False,
            )
            fig_price.add_trace(
                go.Scatter(x=monthly_total["month"], y=monthly_total["average_adr"], name="Average ADR",
                           mode="lines+markers", line=dict(color="#f4a261", width=3)), secondary_y=True,
            )
            fig_price.update_layout(title="Monthly bookings and average daily rate", height=390)
            fig_price.update_xaxes(title_text="Arrival month")
            fig_price.update_yaxes(title_text="Booking records", secondary_y=False)
            fig_price.update_yaxes(title_text="Average ADR", secondary_y=True)
            st.plotly_chart(fig_price, width="stretch")

            monthly_stay = monthly.groupby("month", observed=True)["total_stay_nights"].mean().reset_index()
            fig_stay = px.area(
                monthly_stay, x="month", y="total_stay_nights",
                labels={"month": "Arrival month", "total_stay_nights": "Average stay (nights)"},
                title="Average length of stay over time", color_discrete_sequence=["#4dabf7"],
            )
            fig_stay.update_layout(height=350)
            st.plotly_chart(fig_stay, width="stretch")

        st.subheader("What the models use")
        st.markdown(
            "- **Cancellation prediction:** predicts `is_canceled` (0 = kept, 1 = canceled).\n"
            "- **Forecasting:** predicts daily `y_bookings`, aggregated by arrival date.\n"
            "- **Guest and booking segmentation:** groups records using guest, stay, booking-channel, "
            "and spending characteristics.\n"
            "- **Useful fields:** `hotel`, `arrival_date`, `lead_time`, guest counts, stay nights, `adr`, "
            "`market_segment`, and `deposit_type`."
        )
        st.info(
            "The shared cleaned table keeps duplicate booking rows for forecasting. "
            "Therefore, overview totals represent booking records, not deduplicated reservations."
        )

with cancellation_tab:
    

    cancellation_ui = BASE_DIR / "cancellation_prediction" / "cp_ui.py"
    cancellation_dir = str(cancellation_ui.parent)

    if cancellation_ui.is_file():
        if cancellation_dir not in sys.path:
            sys.path.insert(0, cancellation_dir)

        runpy.run_path(
            str(cancellation_ui),
            run_name="cancellation_dashboard"
        )
    else:
        st.error("Cancellation Prediction UI file not found.")

with segmentation_tab:
    st.header("Guest & Booking Segmentation")
    st.info("Guest and booking segmentation dashboard will appear here.")

with forecasting_tab:
    runpy.run_path(str(FORECAST_UI), run_name="forecast_ui")
