
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pycountry
from pathlib import Path
from datetime import date, timedelta
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from cp_functions import MODEL_FILES, predict_cancellation, calculate_revenue_at_risk, explain_prediction, rank_bookings, get_model_performance


if __name__ == "__main__":
    st.set_page_config(
        page_title="Hotel Booking Cancellation Prediction",
        page_icon="🏨",
        layout="wide",
        initial_sidebar_state="collapsed"
    )


st.title("🏨 Hotel Booking Cancellation Prediction")
st.divider()
tab1, tab2, tab3 = st.tabs([
    "🎯 Cancellation Risk Prediction",
    "📋 Booking Priority Ranking",
    "📊 Model Performance & Reliability"
])



### ------- TAB 1 : BOOKING INPUT & PREDICTION ------- ###

with tab1:

    st.header("🎯 Cancellation Risk Prediction")


    # 1. MODEL SELECTION
    model_options = list(MODEL_FILES.keys())

    model_labels = {
        "Logistic Regression": "Logistic Regression",
        "Random Forest": "Random Forest",
        "CatBoost": "CatBoost",
        "FNN": "Feedforward Neural Network",
        "Gaussian Naive Bayes": "Gaussian Naive Bayes",
        "K-Nearest Neighbors": "K-Nearest Neighbors"
    }

    selected_model = st.radio(
        "Select Machine Learning Model",
        options=model_options,
        index=model_options.index("Random Forest"),
        format_func=lambda model: model_labels[model],
        horizontal=True,
        key="selected_ml_model"
    )



    # 2. LOAD BOOKING FEATURE INFORMATION
    @st.cache_data(show_spinner=False)

    def load_booking_features():

        train_path = (Path(__file__).resolve().parent.parent / "processed_data" / "cp_train.csv")
        train_df = pd.read_csv(train_path)
        X_train = train_df.drop(columns=["is_canceled"])
        feature_columns = X_train.columns.tolist()
        numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()

        categorical_features = [
            col for col in feature_columns
            if col not in numeric_features
        ]

        integer_features = X_train.select_dtypes(include=["integer"]).columns.tolist()
        category_options = {}

        for col in categorical_features:

            options = sorted(X_train[col].dropna().astype(str).unique().tolist())

            if col in {"market_segment", "distribution_channel", "country"}:
                options = [
                    option for option in options
                    if option != "Unknown"
                ]

            category_options[col] = options

        numeric_defaults = (X_train[numeric_features].median().to_dict())
        example_booking = X_train.iloc[0].to_dict()

        return (feature_columns, categorical_features, integer_features, category_options, numeric_defaults, example_booking)

    feature_columns, categorical_features, integer_features, category_options, numeric_defaults, example_booking = load_booking_features()


    # Estimate ADR
    @st.cache_data(show_spinner=False)

    def load_hotel_adr_medians():

        data_path = (Path(__file__).resolve().parent.parent / "hotel_bookings.csv")
        hotel_data = pd.read_csv(data_path, usecols=["hotel", "adr"])
        hotel_data["adr"] = pd.to_numeric(hotel_data["adr"], errors="coerce")
        hotel_data = hotel_data[hotel_data["adr"] > 0]

        return (hotel_data.groupby("hotel")["adr"].median().to_dict())



    # 3. BOOKING INPUT FORM
    booking_panel = st.container(border=True)
    booking_panel.markdown("#### Booking Details")
    booking_panel.caption("Enter booking information to predict cancellation risk.")

    # Booking Date, Check In and Check Out Calendar
    if "booking_date" not in st.session_state:
        st.session_state["booking_date"] = date.today()

    if "booking_check_in" not in st.session_state:
        st.session_state["booking_check_in"] = date.today()

    if "booking_check_out" not in st.session_state:
        st.session_state["booking_check_out"] = (st.session_state["booking_check_in"] + timedelta(days=1))

    # Booking Date Validation
    def update_booking_dates():
        booking_date = st.session_state["booking_date"]
        check_in_date = st.session_state["booking_check_in"]
        check_out_date = st.session_state["booking_check_out"]

        if check_in_date < booking_date:
            st.session_state["booking_check_in"] = booking_date
            check_in_date = booking_date

        if check_out_date <= check_in_date:
            st.session_state["booking_check_out"] = (check_in_date + timedelta(days=1))

    update_booking_dates()
    date_col1, date_col2, date_col3, date_col4 = booking_panel.columns(4)

    with date_col1:
        booking_date = st.date_input("Booking Date", key="booking_date", on_change=update_booking_dates)

    with date_col2:
        check_in = st.date_input("Check-in Date", min_value=booking_date, key="booking_check_in",on_change=update_booking_dates)

    with date_col3:
        check_out = st.date_input("Check-out Date", min_value=check_in + timedelta(days=1), key="booking_check_out")

    with date_col4:
        lead_time_days = (check_in - booking_date).days

        st.number_input(
            "Lead Time (Days)",
            min_value=0,
            value=lead_time_days,
            step=1,
            disabled=True,
            help="Automatically calculated from Booking Date and Check-in Date."
        )


    with booking_panel:

        booking_inputs = {}

        date_features = {
            "lead_time",
            "arrival_month_num",
            "arrival_date_day_of_month",
            "arrival_season",
            "is_weekend_arrival",
            "stays_in_weekend_nights",
            "stays_in_week_nights",
            "total_stay_nights",
            "weekend_stay_ratio"
        }

        history_features = {"has_booking_history", "historical_cancellation_rate"}

        guest_features = {"total_guests", "has_children"}

        standard_features = [
            feature for feature in feature_columns
            if feature not in date_features
            and feature not in guest_features
            and feature not in history_features
        ]



        def reset_previous_booking_history():
            if st.session_state.get("booking_yesno_is_repeated_guest", 0) == 0:
                st.session_state["booking_previous_cancellations"] = 0
                st.session_state["booking_previous_bookings_not_canceled"] = 0


        def render_feature_input(feature):

            feature_labels = {
                "previous_cancellations": "Previous Cancellations",
                "previous_bookings_not_canceled": "Previous Bookings (Not Canceled)",
                "required_car_parking_spaces": "Parking Spaces Required",
                "total_of_special_requests": "Special Requests",
                "days_in_waiting_list": "Days on Waiting List",
                "booking_changes": "Booking Changes"
            }
            label = feature_labels.get(feature, feature.replace("_", " ").title())

            default_value = example_booking[feature]
            zero_default_features = {
                "children",
                "babies",
                "previous_cancellations",
                "previous_bookings_not_canceled",
                "required_car_parking_spaces",
                "total_of_special_requests",
                "days_in_waiting_list",
                "booking_changes",
                "is_repeated_guest"
            }

            if feature in zero_default_features:
                default_value = 0


            if (feature in {"previous_cancellations", "previous_bookings_not_canceled"} and st.session_state.get("booking_yesno_is_repeated_guest", 0) == 0):
                st.number_input(label, min_value=0, value=0, step=1, disabled=True, key=f"booking_disabled_{feature}")
                booking_inputs[feature] = 0
                return


            if feature == "adults":
                booking_inputs[feature] = st.number_input(
                    "Adults",
                    min_value=1,
                    value=(
                        max(1, int(default_value))
                        if pd.notna(default_value)
                        else 1
                    ),
                    step=1,
                    key=f"booking_{feature}"
                )
                return


            if feature in {"has_agent", "has_company", "is_repeated_guest"}:

                question = {"is_repeated_guest": "Repeated Guest", "has_agent": "Agent", "has_company": "Company"}[feature]

                booking_inputs[feature] = st.selectbox(
                    question,
                    options=[0, 1],
                    index=(1 if pd.notna(default_value)and int(default_value) == 1 else 0),
                    format_func=lambda value: ("Yes" if value == 1 else "No"),
                    key=f"booking_yesno_{feature}",
                    on_change=(reset_previous_booking_history if feature == "is_repeated_guest" else None),
                    help=("Select Yes if this guest has previously made a booking." if feature == "is_repeated_guest" else None)
                )
                return


            if feature in categorical_features:
                options = category_options[feature]

                if pd.isna(default_value):
                    default_value = "Unknown"
                else:
                    default_value = str(default_value)


                default_index = (
                    options.index(default_value)
                    if default_value in options
                    else 0
                )

                meal_labels = {
                    "BB": "Bed & Breakfast",
                    "HB": "Half Board",
                    "FB": "Full Board",
                    "SC": "No Meals",
                    "Undefined": "Not Specified (Undefined)"
                }


                def display_category_option(value):

                    if feature == "meal":
                        return meal_labels.get(value, value)

                    if feature == "country":
                        country = pycountry.countries.get(alpha_3=value)

                        if country is not None:
                            return f"{country.name} ({value})"

                        return value
                    return value

                booking_inputs[feature] = st.selectbox(label, options=options, index=default_index, format_func=display_category_option, key=f"booking_{feature}")


            else:
                if pd.isna(default_value):
                    default_value = numeric_defaults.get(feature, 0.0)
                if pd.isna(default_value):
                    default_value = 0.0

                is_integer = feature in integer_features

                if is_integer:
                    booking_inputs[feature] = st.number_input(label, min_value=0, value=max(0, int(default_value)), step=1, key=f"booking_{feature}")
                else:
                    booking_inputs[feature] = st.number_input(label, value=float(default_value), step=0.01,format="%.4f", key=f"booking_{feature}")


        standard_columns = st.columns(4)
        for index, feature in enumerate(standard_features):
            with standard_columns[index % 4]:
                render_feature_input(feature)



        button_col1, button_col2 = st.columns(2)

        with button_col1:
            submitted = st.button("🔍 Predict Cancellation Risk", type="primary", use_container_width=True)

        with button_col2:
            add_to_ranking = st.button("➕ Add Booking to Ranking List", use_container_width=True)




    # 4. INPUT VALIDATION AND FEATURE CALCULATION
    if submitted or add_to_ranking:

        required_fields = ["market_segment", "distribution_channel", "country"]
        missing_fields = [field for field in required_fields if booking_inputs.get(field) in (None, "Please Select")]

        if missing_fields:
            labels = [field.replace("_", " ").title() for field in missing_fields]

            st.error("Please select: " + ", ".join(labels))
            st.stop()

        if check_out <= check_in:
            st.error("Check-out Date must be after Check-in Date.")
            st.stop()

        if booking_date > check_in:
            st.error("Booking Date cannot be after Check-in Date.")
            st.stop()

        booking_inputs["lead_time"] = lead_time_days

        adults = int(booking_inputs["adults"])
        children = int(booking_inputs["children"])
        babies = int(booking_inputs["babies"])
        total_guests = adults + children + babies

        if total_guests == 0:
            st.error("A booking must have at least one guest.")
            st.stop()

        booking_inputs["total_guests"] = total_guests
        booking_inputs["has_children"] = int(children > 0 or babies > 0)

        previous_cancellations = int(booking_inputs["previous_cancellations"])
        previous_not_canceled = int(booking_inputs["previous_bookings_not_canceled"])
        total_previous_bookings = (previous_cancellations + previous_not_canceled)

        if (booking_inputs["is_repeated_guest"] == 1 and total_previous_bookings == 0):

            st.error(
                "Repeated Guest is set to Yes. "
                "Please enter at least one previous booking."
            )
            st.stop()

        booking_inputs["has_booking_history"] = int(total_previous_bookings > 0)
        booking_inputs["historical_cancellation_rate"] = (
            previous_cancellations / total_previous_bookings
            if total_previous_bookings > 0
            else 0.0
        )

        total_nights = (check_out - check_in).days
        weekend_nights = sum((check_in + timedelta(days=i)).weekday() >= 5 for i in range(total_nights))
        weekday_nights = total_nights - weekend_nights

        arrival_month = check_in.month

        if arrival_month in [12, 1, 2]:
            arrival_season = "Winter"
        elif arrival_month in [3, 4, 5]:
            arrival_season = "Spring"
        elif arrival_month in [6, 7, 8]:
            arrival_season = "Summer"
        else:
            arrival_season = "Autumn"


        booking_inputs.update({
            "arrival_month_num": arrival_month,
            "arrival_date_day_of_month": check_in.day,
            "arrival_season": arrival_season,
            "is_weekend_arrival": int(check_in.weekday() >= 5),
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": weekday_nights,
            "total_stay_nights": total_nights,
            "weekend_stay_ratio": weekend_nights / total_nights
        })


        missing_features = set(feature_columns) - set(booking_inputs)

        if missing_features:
            st.error(f"Missing model features: {sorted(missing_features)}")
            st.stop()



        # 5. AUTOMATIC ADR ESTIMATION
        try:
            adr_medians = load_hotel_adr_medians()
            adr = float(adr_medians[booking_inputs["hotel"]])

        except (FileNotFoundError, ValueError, KeyError) as error:
            st.error(f"Unable to estimate ADR: {error}")
            st.stop()



    # 6. ADD BOOKING TO RANKING LIST
    if "ranking_bookings" not in st.session_state:
        st.session_state["ranking_bookings"] = []

    if add_to_ranking:

        new_booking = booking_inputs.copy()
        new_booking["adr"] = float(adr)

        if "next_booking_id" not in st.session_state:     # Generate a unique booking ID
            st.session_state["next_booking_id"] = 1

        booking_number = st.session_state["next_booking_id"]
        new_booking["booking_id"] = (f"BK-{booking_number:03d}")

        st.session_state["ranking_bookings"].append(new_booking)
        st.session_state["next_booking_id"] += 1
        st.success(f"Booking BK-{booking_number:03d} added to Ranking List!")



    # 7. CANCELLATION RISK PREDICTION RESULTS
    if submitted:

        booking_inputs["adr"] = adr

        try:
            result = calculate_revenue_at_risk(booking_data=booking_inputs, model_name=selected_model)
            prediction = result.iloc[0]

            left_space, result_center, right_space = st.columns([1.5, 2, 1.5])

            with result_center:
                with st.container(border=True):

                    st.markdown("**Prediction Results**")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Cancellation Probability", f"{prediction['Cancellation Probability (%)']:.2f}%")
                    with col2:
                        st.metric("Risk Level", prediction["Risk Level"])

                    st.divider()

                    st.markdown("**Risk Level Guide**")
                    low_col, medium_col, high_col = st.columns(3)
                    with low_col:
                        st.markdown("🟢 **Low Risk**  \n0% – below 30%")
                    with medium_col:
                        st.markdown("🟡 **Medium Risk**  \n30% – below 70%")
                    with high_col:
                        st.markdown("🔴 **High Risk**  \n70% – 100%")




            # 8. LOCAL SHAP EXPLANATION
            st.divider()
            st.subheader("🔍 SHAP Local Explanation")
            st.write(
                "Understand which booking features "
                "increase or decrease the predicted "
                "cancellation risk."
            )

            if selected_model in ["CatBoost", "Logistic Regression", "Random Forest", "FNN", "Gaussian Naive Bayes", "K-Nearest Neighbors"]:
                try:
                    with st.spinner("Calculating SHAP explanation..."):
                        explanation = explain_prediction(booking_data=booking_inputs, model_name=selected_model, top_n=10)

                    shap_df = explanation["SHAP Explanation"].copy()

                    st.markdown("**Top 10 Features Affecting This Booking**")

                    display_df = shap_df[["Feature", "Feature Value", "SHAP Value", "Impact Direction"]].copy()
                    display_df["Feature"] = (display_df["Feature"].str.replace("_", " ", regex=False).str.title())
                    display_df["Impact Direction"] = (
                        display_df["Impact Direction"].replace({
                            "Increases Cancellation Risk": "Increase",
                            "Decreases Cancellation Risk": "Decrease",
                            "No Impact": "No Change"
                        })
                    )

                    display_df = display_df.rename(columns={"Impact Direction": "Cancellation Risk"})
                    styled_table = (
                        display_df.style
                        .hide(axis="index")
                        .format({"SHAP Value": "{:.4f}"})
                        .set_properties(**{"text-align": "center"})
                        .set_table_styles([
                            {
                                "selector": "th",
                                "props": [
                                    ("text-align", "center"),
                                    ("padding", "10px"),
                                    ("border", "1px solid #dddddd")
                                ]
                            },
                            {
                                "selector": "td",
                                "props": [
                                    ("text-align", "center"),
                                    ("padding", "8px"),
                                    ("border", "1px solid #dddddd")
                                ]
                            },
                            {
                                "selector": "",
                                "props": [
                                    ("width", "100%"),
                                    ("border-collapse", "collapse")
                                ]
                            }
                        ])
                    )

                    st.markdown(styled_table.to_html(), unsafe_allow_html=True)


                    st.markdown("**Feature Contributions**")
                    chart_df = shap_df[["Feature", "SHAP Value"]].copy()
                    chart_df["Feature"] = (chart_df["Feature"].str.replace("_", " ", regex=False).str.title())
                    chart_df = chart_df.set_index("Feature")
                    st.bar_chart(chart_df, horizontal=True, height=400)


                except Exception as error:
                    st.warning(f"Prediction completed, but SHAP explanation could not be displayed: {error}")

        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Prediction failed: {error}")





### ------- TAB 2: BOOKING PRIORITY RANKING ------- ###

with tab2:

    st.header("📋 Booking Priority Ranking")

    # 1. RANKING MODEL SELECTION
    ranking_model = st.radio(
        "Select Ranking Model",
        options=model_options,
        index=model_options.index("Random Forest"),
        format_func=lambda model: model_labels[model],
        horizontal=True,
        key="tab2_ranking_model"
    )

    bookings = st.session_state.get("ranking_bookings", [])

    if len(bookings) == 0:
        st.warning(
            "No bookings have been added yet. "
            "Go to Tab 1, enter booking information, "
            "and click 'Add Booking to Ranking List'."
        )

    else:

        # 2. RANKING CONTROLS
        col1, col2 = st.columns(2)
        with col1:
            run_ranking = st.button("📊 Rank Bookings", type="primary", use_container_width=True)
        with col2:
            clear_bookings = st.button("🗑️ Clear Booking List", use_container_width=True)


        if clear_bookings:
            st.session_state["ranking_bookings"] = []
            st.session_state["next_booking_id"] = 1
            st.session_state.pop("ranking_results", None)

            st.rerun()



        # 3. BOOKING PRIORITY RANKING PROCESS
        if run_ranking:
            try:
                with st.spinner("Calculating booking priorities..."):
                    ranked_results = rank_bookings(booking_data=pd.DataFrame(bookings), model_name=ranking_model)

                st.session_state["ranking_results"] = (ranked_results)
                st.session_state["ranking_model"] = ranking_model
                st.session_state["ranking_booking_ids"] = [
                    booking["booking_id"]
                    for booking in bookings
                ]

            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Booking ranking failed: {error}")


        current_booking_ids = [booking["booking_id"] for booking in bookings]
        results_are_current = (
            "ranking_results" in st.session_state
            and st.session_state.get("ranking_model") == ranking_model
            and st.session_state.get("ranking_booking_ids") == current_booking_ids
        )

        if results_are_current:
            ranked_results = st.session_state["ranking_results"]
            st.divider()



            # 4. RANKING SUMMARY
            total_bookings = len(ranked_results)
            high_risk_count = (ranked_results["Risk Level"] == "High Risk").sum()
            total_revenue_at_risk = (ranked_results["Expected Revenue at Risk"].sum())
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Bookings", total_bookings)
            with col2:
                st.metric("High Risk Bookings", int(high_risk_count))
            with col3:
                st.metric("Total Expected Revenue at Risk",f"{total_revenue_at_risk:,.2f}")



            # 5. BOOKING PRIORITY RANKING RESULTS
            st.subheader("Booking Priority Ranking Results")

            display_columns = [
                "Priority Rank",
                "Booking ID",
                "Total Nights",
                "ADR",
                "Estimated Booking Revenue",
                "Cancellation Probability (%)",
                "Risk Level",
                "Expected Revenue at Risk"
            ]

            ranking_table = ranked_results[display_columns].copy()
            ranking_table = ranking_table.rename(columns={
                "Priority Rank": "Rank",
                "ADR": "ADR / Night",
                "Estimated Booking Revenue": "Booking Revenue",
                "Cancellation Probability (%)": "Cancellation (%)",
                "Expected Revenue at Risk": "Revenue at Risk"
            })

            risk_colors = {
                "Low Risk": "#e8f6ed",
                "Medium Risk": "#fff4df",
                "High Risk": "#fde8e8"
            }

            def highlight_risk_row(row):
                color = risk_colors.get(row["Risk Level"], "#ffffff")
                return [f"background-color: {color}"] * len(row)


            styled_ranking = (
                ranking_table.style
                .hide(axis="index")
                .format({
                    "Total Nights": "{:.0f}",
                    "ADR / Night": "{:,.2f}",
                    "Booking Revenue": "{:,.2f}",
                    "Cancellation (%)": "{:.2f}",
                    "Revenue at Risk": "{:,.2f}"
                })
                .apply(highlight_risk_row, axis=1)
                .set_properties(**{"text-align": "center"})
                .set_table_styles([
                    {
                        "selector": "",
                        "props": [
                            ("width", "100%"),
                            ("border-collapse", "collapse"),
                            ("font-size", "14px")
                        ]
                    },
                    {
                        "selector": "th",
                        "props": [
                            ("text-align", "center"),
                            ("padding", "12px 8px"),
                            ("border", "1px solid #dddddd")
                        ]
                    },
                    {
                        "selector": "td",
                        "props": [
                            ("text-align", "center"),
                            ("padding", "12px 8px"),
                            ("border", "1px solid #dddddd")
                        ]
                    }
                ])
            )

            st.markdown(styled_ranking.to_html(), unsafe_allow_html=True)





### ------- TAB 3 : MODEL PERFORMANCE ------- ###

with tab3:

    st.header("📊 Model Performance & Reliability")

    try:
        # 1. OVERALL MODEL PERFORMANCE COMPARISON
        st.subheader("Model Performance Comparison")

        df = get_model_performance().drop(columns=["Version"])
        df = df.rename(columns={"F1-score": "F1", "PR-AUC (AP)": "PR-AUC"})

        higher_better = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Overall Score"]

        styled_table = (
            df.style
            .hide(axis="index")
            .format(precision=4)
            .highlight_max(subset=higher_better, color="#cce8d0")
            .set_properties(**{"text-align": "center"})
            .set_table_styles([
                {
                    "selector": "",
                    "props": [
                        ("width", "100%"),
                        ("table-layout", "fixed"),
                        ("border-collapse", "collapse"),
                        ("font-size", "14px")
                    ]
                },
                {
                    "selector": "th.col0",
                    "props": [("width", "20%")]
                },
                {
                    "selector": "th",
                    "props": [
                        ("text-align", "center"),
                        ("padding", "10px 12px"),
                        ("white-space", "nowrap"),
                        ("border", "1px solid #dddddd")
                    ]
                },
                {
                    "selector": "td",
                    "props": [
                        ("text-align", "center"),
                        ("padding", "10px 12px"),
                        ("border", "1px solid #dddddd")
                    ]
                }
            ])
        )

        st.markdown(styled_table.to_html(), unsafe_allow_html=True)



        # 2. ROC AND PRECISION-RECALL CURVES
        st.divider()
        st.subheader("ROC & Precision-Recall Curves")
        @st.cache_data(show_spinner=False)
        def get_curve_data(include_knn):
            validation_path = (
                Path(__file__).resolve().parent.parent
                / "processed_data"
                / "cp_validation.csv"
            )

            validation_df = pd.read_csv(validation_path)

            X = validation_df.drop(columns=["is_canceled"])
            y = validation_df["is_canceled"].to_numpy()

            probabilities = {}

            curve_models = list(MODEL_FILES.keys())

            # KNN is optional because full-validation
            # prediction is computationally expensive.
            if not include_knn:
                curve_models.remove("K-Nearest Neighbors")

            for model in curve_models:
                result = predict_cancellation(X,model_name=model)

                probabilities[model] = (result["Cancellation Probability"].to_numpy())

            return y, probabilities


        with st.spinner("Loading model curves..."):
            y_true, model_probabilities = get_curve_data(True)

        roc_fig, roc_ax = plt.subplots(figsize=(6, 4))
        pr_fig, pr_ax = plt.subplots(figsize=(6, 4))

        for model, probs in model_probabilities.items():
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = roc_auc_score(y_true, probs)

            precision, recall, _ = precision_recall_curve(y_true, probs)
            ap = average_precision_score(y_true, probs)

            roc_ax.plot(fpr, tpr, label=model)
            pr_ax.plot(recall, precision, label=model)

        # ROC curve
        roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        roc_ax.set_xlabel("False Positive Rate")
        roc_ax.set_ylabel("True Positive Rate")
        roc_ax.set_title("ROC Curve")
        roc_ax.legend(fontsize=8)
        roc_ax.grid(alpha=0.2)

        # Precision-Recall curve
        pr_ax.axhline(y_true.mean(), color="gray", linestyle="--", linewidth=1)
        pr_ax.set_xlabel("Recall")
        pr_ax.set_ylabel("Precision")
        pr_ax.set_title("Precision-Recall Curve")
        pr_ax.legend(fontsize=8)
        pr_ax.grid(alpha=0.2)

        col1, col2 = st.columns(2)

        with col1:
            st.pyplot(roc_fig, use_container_width=True)

        with col2:
            st.pyplot(pr_fig, use_container_width=True)

        plt.close(roc_fig)
        plt.close(pr_fig)




        # 3. DEFAULT VS TUNED MODEL PERFORMANCE
        st.divider()
        st.subheader("Default vs Tuned Model Performance")

        comparison_path = Path(__file__).resolve().parent / "results" / "default_vs_tuned_comparison.csv"
        comparison_df = pd.read_csv(comparison_path)

        models = ["Logistic Regression", "Random Forest", "CatBoost", "FNN", "Gaussian Naive Bayes", "K-Nearest Neighbors"]
        metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC (AP)"]

        col1, col2 = st.columns(2)

        for i, model in enumerate(models):
            with [col1, col2][i % 2]:

                st.markdown(f"**{model}**")

                model_df = comparison_df[comparison_df["Model"] == model]
                table = model_df.set_index("Metric").loc[metrics, ["Default", "Tuned / Selected"]].T
                table.index = ["Default", "Tuned"]
                table.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

                styled = (
                    table.style
                    .format("{:.4f}")
                    .highlight_max(axis=0, color="#cce8d0")
                    .set_properties(**{"text-align": "center"})
                    .set_table_styles([
                        {
                            "selector": "",
                            "props": [
                                ("width", "100%"),
                                ("table-layout", "fixed"),
                                ("border-collapse", "collapse"),
                                ("font-size", "13px")
                            ]
                        },
                        {
                            "selector": "th, td",
                            "props": [
                                ("text-align", "center"),
                                ("padding", "8px 6px"),
                                ("border", "1px solid #dddddd"),
                                ("white-space", "nowrap")
                            ]
                        }
                    ])
                )

                st.markdown(styled.to_html(), unsafe_allow_html=True)



        # 4. CONFUSION MATRICES
        st.divider()
        st.subheader("Confusion Matrices")
        @st.cache_data(show_spinner=False)

        def get_confusion_matrix(model_name):
            probabilities = model_probabilities[model_name]
            predictions = (probabilities >= 0.50).astype(int)
            return confusion_matrix(y_true, predictions,  labels=[0, 1])


        models = list(model_probabilities.keys())
        columns = st.columns(2)

        for i, model in enumerate(models):
            with columns[i % 2]:
                
                st.markdown(f"**{model}**")
                
                with st.spinner(f"Loading {model}..."):
                    cm = get_confusion_matrix(model)


                tn, fp, fn, tp = cm.ravel()

                cm_df = pd.DataFrame(
                    [
                        [f"{tp:,}", f"{fn:,}"],
                        [f"{fp:,}", f"{tn:,}"]
                    ],
                    index=["Actual Yes", "Actual No"],
                    columns=["Predicted Yes", "Predicted No"]
                )

                styled_cm = (
                    cm_df.style
                    .set_table_styles([
                        {
                            "selector": "",
                            "props": [
                                ("width", "100%"),
                                ("table-layout", "fixed"),
                                ("border-collapse", "collapse"),
                                ("font-size", "14px")
                            ]
                        },
                        {
                            "selector": "th, td",
                            "props": [
                                ("text-align", "center !important"),
                                ("vertical-align", "middle"),
                                ("padding", "12px 8px"),
                                ("border", "1px solid #dddddd")
                            ]
                        },
                        {
                            "selector": "td.row0.col0, td.row1.col1",
                            "props": [
                                ("background-color", "#cfe4f8"),
                                ("color", "#173d58")
                            ]
                        },
                        {
                            "selector": "td.row0.col1, td.row1.col0",
                            "props": [
                                ("background-color", "#f8d6d6"),
                                ("color", "#702626")
                            ]
                        }
                    ])
                )

                st.markdown(styled_cm.to_html(), unsafe_allow_html=True)



        # 5. GLOBAL FEATURE IMPORTANCE
        st.divider()
        st.subheader("Global Feature Importance")
        @st.cache_data(show_spinner=False)
        
        def get_global_importance(model_name, sample_size=2000, repeats=2):

            # Use a fixed validation sample.
            # KNN uses a smaller sample to reduce computation time.
            validation_path = (Path(__file__).resolve().parent.parent / "processed_data" / "cp_validation.csv")
            df = pd.read_csv(validation_path).sample(n=sample_size, random_state=42)
            
            X = df.drop(columns=["is_canceled"])
            y = df["is_canceled"]

            original_prob = predict_cancellation(X, model_name)["Cancellation Probability"]
            baseline_auc = roc_auc_score(y, original_prob)
            rng = np.random.default_rng(42)
            importance = []

            for feature in X.columns:
                auc_drops = []

                for _ in range(repeats):
                    X_shuffled = X.copy()
                    X_shuffled[feature] = rng.permutation(X[feature].to_numpy())
                    shuffled_prob = predict_cancellation(X_shuffled, model_name)["Cancellation Probability"]
                    auc_drops.append(baseline_auc - roc_auc_score(y, shuffled_prob))

                importance.append({"Feature": feature, "Importance": np.mean(auc_drops)})

            return pd.DataFrame(importance).nlargest(10, "Importance")

        models = list(MODEL_FILES.keys())

        columns = st.columns(2)

        for i, model in enumerate(models):
            with columns[i % 2]:


                st.markdown(f"**{model}**")

                if model == "K-Nearest Neighbors":
                    sample_size = 400
                    repeats = 1
                else:
                    sample_size = 2000
                    repeats = 2

                with st.spinner(f"Calculating {model} importance..."):
                    importance_df = get_global_importance(model, sample_size, repeats)

                st.bar_chart(importance_df.set_index("Feature")["Importance"], horizontal=True, height=350)


    except (FileNotFoundError, ValueError, KeyError, AssertionError) as error:
        st.error(f"Unable to load model performance: {error}")