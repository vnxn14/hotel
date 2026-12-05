"""Main navigation for the Hotel Booking Analytics and Decision Support System."""
from pathlib import Path
import runpy
import sys
import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
FORECAST_UI = BASE_DIR / "UI_forecast.py"
SEGMENTATION_UI = BASE_DIR / "Booking Guest Segmentation" / "app.py"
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
    ["Dataset Overview", "Cancellation risk", "Guest & booking segmentation", "Forecasting"],
    key="hotel_dashboard_tab",
    on_change="rerun",
)


@st.cache_data
def load_base_data() -> pd.DataFrame:
    """Load the shared cleaned booking table used by all project branches."""
    frame = pd.read_csv(BASE_DATA, parse_dates=["arrival_date"])
    return frame


def render_overview() -> None:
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
            st.caption("Compare cancellation patterns across booking records. Rates describe associations, not causes.")
            c1, c2 = st.columns(2)
            with c1:
                lead_view = df.loc[df["lead_time"].le(365)].copy()
                lead_view["Cancellation"] = lead_view["is_canceled"].map({0: "Not canceled", 1: "Canceled"})
                fig_lead = px.box(
                    lead_view, x="Cancellation", y="lead_time", color="Cancellation",
                    color_discrete_map={"Not canceled": "#22c3a6", "Canceled": "#f4a261"},
                    labels={"lead_time": "Days between booking and arrival"},
                    title="Canceled bookings tend to be made further ahead",
                )
                fig_lead.update_layout(showlegend=False, height=360)
                st.plotly_chart(fig_lead, width="stretch")
                st.caption("Shows bookings made up to 365 days before arrival; the center line is the median.")
            with c2:
                deposit_rates = df.groupby("deposit_type", observed=True)["is_canceled"].agg(
                    cancellation_rate="mean", records="size"
                ).reset_index()
                deposit_rates["cancellation_rate"] *= 100
                fig_deposit = px.bar(
                    deposit_rates, x="deposit_type", y="cancellation_rate", text="cancellation_rate",
                    color="deposit_type", hover_data={"records": ":,", "cancellation_rate": ":.1f"},
                    labels={"deposit_type": "Deposit type", "cancellation_rate": "Canceled bookings (%)"},
                    title="Cancellation rates differ by deposit type",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_deposit.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_deposit.update_layout(showlegend=False, height=360, yaxis_range=[0, 110])
                st.plotly_chart(fig_deposit, width="stretch")
                st.caption("Hover over a bar to see how many bookings are in that deposit group.")

            request_rates = df.groupby("total_of_special_requests", observed=True)["is_canceled"].agg(
                cancellation_rate="mean", records="size"
            ).reset_index()
            request_rates["cancellation_rate"] *= 100
            fig_requests = px.bar(
                request_rates, x="total_of_special_requests", y="cancellation_rate", text="cancellation_rate",
                hover_data={"records": ":,", "cancellation_rate": ":.1f"},
                labels={"total_of_special_requests": "Number of special requests",
                        "cancellation_rate": "Canceled bookings (%)"},
                title="Bookings with more requests are canceled less often",
                color="cancellation_rate", color_continuous_scale="Tealgrn",
            )
            fig_requests.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            request_axis_max = max(10, min(110, request_rates["cancellation_rate"].max() * 1.2))
            fig_requests.update_layout(height=340, yaxis_range=[0, request_axis_max])
            st.plotly_chart(fig_requests, width="stretch")
            st.caption("Hover to see group sizes. This pattern does not show that requests cause lower cancellation.")

        with segment_eda:
            st.caption("These summaries compare typical room rates, stay lengths, and guest groups.")
            rate_by_segment = df.groupby(["market_segment", "hotel"], observed=True).agg(
                median_adr=("adr", "median"), records=("adr", "size")
            ).reset_index()
            segment_order = rate_by_segment.groupby("market_segment")["median_adr"].median().sort_values().index.tolist()
            fig_value = px.bar(
                rate_by_segment, x="market_segment", y="median_adr", color="hotel", barmode="group",
                category_orders={"market_segment": segment_order},
                hover_data={"records": ":,", "median_adr": ":.2f"},
                labels={"market_segment": "Booking segment", "median_adr": "Typical daily rate", "hotel": "Hotel type"},
                title="Typical daily room rate by booking segment",
                color_discrete_map={"City Hotel": "#22c3a6", "Resort Hotel": "#f4a261"},
            )
            fig_value.update_layout(height=400, xaxis_tickangle=-20, legend_title_text="Hotel type")
            st.plotly_chart(fig_value, width="stretch")
            st.caption("Typical rate is the median daily rate; hover over bars for booking counts.")

            stay_counts = df.groupby(
                ["stays_in_week_nights", "stays_in_weekend_nights"], observed=True
            ).size().reset_index(name="Bookings")
            stay_counts = stay_counts[
                (stay_counts["stays_in_week_nights"] <= 14)
                & (stay_counts["stays_in_weekend_nights"] <= 6)
            ]
            stay_counts["Stay pattern"] = (
                stay_counts["stays_in_week_nights"].astype(str) + " weeknights + "
                + stay_counts["stays_in_weekend_nights"].astype(str) + " weekend nights"
            )
            stay_counts = stay_counts.nlargest(10, "Bookings").sort_values("Bookings")
            fig_stays = px.bar(
                stay_counts, x="Bookings", y="Stay pattern", orientation="h", text="Bookings",
                hover_data={"stays_in_week_nights": True, "stays_in_weekend_nights": True},
                labels={"Bookings": "Booking records", "Stay pattern": "Length of stay"},
                title="10 most common stay lengths",
                color="Bookings", color_continuous_scale="Tealgrn",
            )
            fig_stays.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_stays.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_stays, width="stretch")
            st.caption("Only stay combinations up to 14 weeknights and 6 weekend nights are included.")

            guest_groups = pd.Series("Group / other", index=df.index)
            guest_groups.loc[df["total_guests"].eq(1)] = "Solo"
            guest_groups.loc[
                df["adults"].eq(2) & df["children"].eq(0) & df["babies"].eq(0)
            ] = "Two adults"
            guest_groups.loc[(df["children"] + df["babies"]).gt(0)] = "Family with children"
            guest_mix = guest_groups.value_counts().rename_axis("Guest group").reset_index(name="Records")
            guest_mix = guest_mix.sort_values("Records")
            fig_guests = px.bar(
                guest_mix, x="Records", y="Guest group", orientation="h", text="Records",
                labels={"Records": "Booking records", "Guest group": "Guest group"},
                title="Most bookings guest groups", color="Guest group",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_guests.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_guests.update_layout(height=360, showlegend=False)
            st.plotly_chart(fig_guests, width="stretch")

        with forecast_eda:
            st.caption("Monthly summaries show patterns in this 26-month dataset; they do not establish cause and effect.")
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
            p1, p2 = st.columns(2)
            with p1:
                fig_monthly_bookings = px.bar(
                    monthly_total, x="month", y="bookings",
                    labels={"month": "Arrival month", "bookings": "Booking records"},
                    title="Booking records rise and fall by month", color_discrete_sequence=["#22c3a6"],
                )
                fig_monthly_bookings.update_layout(height=360)
                st.plotly_chart(fig_monthly_bookings, width="stretch")
            with p2:
                fig_monthly_adr = px.line(
                    monthly_total, x="month", y="average_adr", markers=True,
                    labels={"month": "Arrival month", "average_adr": "Average daily rate"},
                    title="Average daily rate over time", color_discrete_sequence=["#f4a261"],
                )
                fig_monthly_adr.update_layout(height=360)
                st.plotly_chart(fig_monthly_adr, width="stretch")

            monthly_stay = monthly.groupby("month", observed=True)["total_stay_nights"].mean().reset_index()
            fig_stay = px.line(
                monthly_stay, x="month", y="total_stay_nights",
                labels={"month": "Arrival month", "total_stay_nights": "Average stay (nights)"},
                title="Average length of stay over time", color_discrete_sequence=["#4dabf7"],
                markers=True,
            )
            fig_stay.update_layout(height=350)
            st.plotly_chart(fig_stay, width="stretch")

if overview_tab.open:
    with overview_tab:
        render_overview()

if cancellation_tab.open:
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

if segmentation_tab.open:
    with segmentation_tab:
        st.header("Guest & Booking Segmentation")
        if SEGMENTATION_UI.is_file():
            segmentation_dir = str(SEGMENTATION_UI.parent)
            if segmentation_dir not in sys.path:
                sys.path.append(segmentation_dir)
            runpy.run_path(str(SEGMENTATION_UI), run_name="segmentation_dashboard")
        else:
            st.error("Segmentation dashboard file not found.")

if forecasting_tab.open:
    with forecasting_tab:
        runpy.run_path(str(FORECAST_UI), run_name="forecast_ui")
