
# ==========================================
# PHASE 4: HOTEL BOOKING STREAMLIT DASHBOARD
# ==========================================

import streamlit as st

from cp_functions import MODEL_FILES


# ==========================================
# STEP 26.1: DASHBOARD CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# DASHBOARD TITLE
# ==========================================

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Machine Learning-Based Hotel Booking "
    "Cancellation Risk Prediction and Decision Support System"
)

st.divider()


# ==========================================
# SIDEBAR: MODEL SELECTION
# ==========================================

st.sidebar.header("⚙️ Model Settings")

model_options = list(MODEL_FILES.keys())

selected_model = st.sidebar.selectbox(
    "Select Machine Learning Model",
    options=model_options,
    index=model_options.index("CatBoost")
)

st.sidebar.success(
    f"Selected Model: {selected_model}"
)

st.sidebar.divider()

st.sidebar.info(
    "CatBoost Tuned V2 is the recommended "
    "default model based on validation "
    "performance and probability reliability."
)


# ==========================================
# CREATE THREE DASHBOARD TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "🎯 Cancellation Risk Prediction",
    "📋 Booking Priority Ranking",
    "📊 Model Performance & Reliability"
])



# ==========================================
# STEP 27.1: TAB 1 - BOOKING INPUT & PREDICTION
# ==========================================

with tab1:

    import pandas as pd
    from pathlib import Path
    from cp_functions import (
        calculate_revenue_at_risk,
        explain_prediction
    )

    st.header("🎯 Cancellation Risk Prediction")

    st.write(
        "Enter hotel booking information to predict "
        "the cancellation probability and revenue at risk."
    )

    st.info(f"Selected Model: {selected_model}")

    # ======================================
    # LOAD TRAINING FEATURE INFORMATION
    # ======================================

    @st.cache_data(show_spinner=False)
    def load_booking_features():

        train_path = (
            Path(__file__).resolve().parent.parent
            / "processed_data"
            / "cp_train.csv"
        )

        train_df = pd.read_csv(train_path)

        X_train = train_df.drop(
            columns=["is_canceled"]
        )

        feature_columns = X_train.columns.tolist()

        numeric_features = X_train.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = [
            col for col in feature_columns
            if col not in numeric_features
        ]

        integer_features = X_train.select_dtypes(
            include=["integer"]
        ).columns.tolist()

        category_options = {}

        for col in categorical_features:

            options = sorted(
                X_train[col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if "Unknown" not in options:
                options.append("Unknown")

            category_options[col] = options

        numeric_defaults = (
            X_train[numeric_features]
            .median()
            .to_dict()
        )

        example_booking = X_train.iloc[0].to_dict()

        return (
            feature_columns,
            categorical_features,
            integer_features,
            category_options,
            numeric_defaults,
            example_booking
        )

    (
        feature_columns,
        categorical_features,
        integer_features,
        category_options,
        numeric_defaults,
        example_booking
    ) = load_booking_features()

    # ======================================
    # CREATE BOOKING INPUT FORM
    # ======================================

    st.subheader("Booking Information")

    st.caption(
        "Fields are pre-filled with an example from "
        "the training dataset. Edit them to describe "
        "the booking you want to evaluate."
    )

    with st.form("booking_prediction_form"):

        booking_inputs = {}

        
        # ======================================
        # STEP 28.1: ORGANIZE BOOKING FEATURES
        # ======================================

        advanced_features = {
            "historical_cancellation_rate",
            "weekend_stay_ratio"
        }

        standard_features = [
            feature for feature in feature_columns
            if feature not in advanced_features
        ]

        available_advanced_features = [
            feature for feature in feature_columns
            if feature in advanced_features
        ]

        # ======================================
        # REUSABLE FEATURE INPUT
        # ======================================

        def render_feature_input(feature):

            label = feature.replace("_", " ").title()

            default_value = example_booking[feature]

            # Categorical features
            if feature in categorical_features:

                options = category_options[feature]

                if pd.isna(default_value):
                    default_value = "Unknown"
                else:
                    default_value = str(default_value)

                default_index = (
                    options.index(default_value)
                    if default_value in options
                    else options.index("Unknown")
                )

                booking_inputs[feature] = st.selectbox(
                    label,
                    options=options,
                    index=default_index,
                    key=f"booking_{feature}"
                )

            # Numerical features
            else:

                if pd.isna(default_value):
                    default_value = numeric_defaults.get(
                        feature, 0.0
                    )

                if pd.isna(default_value):
                    default_value = 0.0

                is_integer = feature in integer_features

                booking_inputs[feature] = st.number_input(
                    label,
                    value=float(default_value),
                    step=1.0 if is_integer else 0.01,
                    format="%.0f" if is_integer else "%.4f",
                    key=f"booking_{feature}"
                )

        # ======================================
        # STANDARD BOOKING DETAILS
        # ======================================

        st.markdown("#### Standard Booking Details")

        standard_columns = st.columns(3)

        for index, feature in enumerate(standard_features):

            with standard_columns[index % 3]:

                render_feature_input(feature)

        # ======================================
        # ADVANCED / ENGINEERED FEATURES
        # ======================================

        if available_advanced_features:

            with st.expander(
                "🧠 Advanced / Engineered Features",
                expanded=False
            ):

                st.caption(
                    "These features require additional "
                    "booking history or feature engineering. "
                    "The displayed values are examples "
                    "from the training dataset."
                )

                advanced_columns = st.columns(2)

                for index, feature in enumerate(
                    available_advanced_features
                ):

                    with advanced_columns[index % 2]:

                        render_feature_input(feature)


        # ==================================
        # EXTRA BUSINESS INPUT
        # ==================================

        st.divider()

        st.subheader("Revenue Information")

        adr = st.number_input(
            "Average Daily Rate (ADR)",
            min_value=0.0,
            value=150.0,
            step=10.0,
            help=(
                "Average room revenue per night. "
                "This is a business input, "
                "not an ML model feature."
            )
        )

       
        # ======================================
        # PREDICTION AND RANKING BUTTONS
        # ======================================

        button_col1, button_col2 = st.columns(2)

        with button_col1:

            submitted = st.form_submit_button(
                "🔍 Predict Cancellation Risk",
                type="primary",
                use_container_width=True
            )

        with button_col2:

            add_to_ranking = st.form_submit_button(
                "➕ Add Booking to Ranking List",
                use_container_width=True
            )


    # ======================================
    # STEP 29.1: STORE BOOKINGS FOR RANKING
    # ======================================

    # Initialize booking list
    if "ranking_bookings" not in st.session_state:

        st.session_state["ranking_bookings"] = []

    if add_to_ranking:

        # Copy the 29 ML input features
        new_booking = booking_inputs.copy()

        # Add extra revenue information
        new_booking["adr"] = float(adr)

        # Generate a unique booking ID
        if "next_booking_id" not in st.session_state:

            st.session_state["next_booking_id"] = 1

        booking_number = st.session_state[
            "next_booking_id"
        ]

        new_booking["booking_id"] = (
            f"BK-{booking_number:03d}"
        )

        # Store the booking
        st.session_state["ranking_bookings"].append(
            new_booking
        )

        # Update the next ID
        st.session_state["next_booking_id"] += 1

        st.success(
            f"Booking BK-{booking_number:03d} "
            "added to Ranking List!"
        )

    st.caption(
        "Bookings in Ranking List: "
        f"{len(st.session_state['ranking_bookings'])}"
    )



    # ======================================
    # DISPLAY PREDICTION RESULTS
    # ======================================

    if submitted:

        booking_inputs["adr"] = adr

        try:

            result = calculate_revenue_at_risk(
                booking_data=booking_inputs,
                model_name=selected_model
            )

            prediction = result.iloc[0]

            st.success("Prediction Completed!")

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Cancellation Probability",
                    f"{prediction['Cancellation Probability (%)']:.2f}%"
                )

            with col2:

                st.metric(
                    "Risk Level",
                    prediction["Risk Level"]
                )

            with col3:

                st.metric(
                    "Expected Revenue at Risk",
                    f"{prediction['Expected Revenue at Risk']:,.2f}"
                )

            st.write(
                "**Prediction Status:**",
                prediction["Prediction Status"]
            )

            st.write(
                "**Estimated Booking Revenue:**",
                f"{prediction['Estimated Booking Revenue']:,.2f}"
            )

            with st.expander("View Full Prediction Results"):

                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Revenue is expressed in the same currency "
                "as the entered ADR. Revenue at risk is "
                "an estimate, not a guaranteed loss."
            )
            
            
            # ======================================
            # STEP 27.3: SHAP LOCAL EXPLANATION UI
            # ======================================

            st.divider()

            st.subheader("🔍 SHAP Local Explanation")

            st.write(
                "Understand which booking features "
                "increase or decrease the predicted "
                "cancellation risk."
            )

            # SHAP currently supports CatBoost only
            if selected_model == "CatBoost":

                try:

                    with st.spinner(
                        "Calculating SHAP explanation..."
                    ):

                        explanation = explain_prediction(
                            booking_data=booking_inputs,
                            model_name="CatBoost",
                            top_n=10
                        )

                    shap_df = explanation[
                        "SHAP Explanation"
                    ].copy()

                    # ==================================
                    # DISPLAY SHAP EXPLANATION TABLE
                    # ==================================

                    st.markdown(
                        "**Top 10 Features Affecting "
                        "This Booking**"
                    )

                    display_df = shap_df[
                        [
                            "Feature",
                            "Feature Value",
                            "SHAP Value",
                            "Impact Direction"
                        ]
                    ].copy()

                    display_df["SHAP Value"] = (
                        display_df["SHAP Value"]
                        .round(4)
                    )

                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # ==================================
                    # DISPLAY SHAP BAR CHART
                    # ==================================

                    st.markdown(
                        "**Feature Contributions**"
                    )

                    chart_df = shap_df[
                        ["Feature", "SHAP Value"]
                    ].copy()

                    chart_df = chart_df.set_index(
                        "Feature"
                    )

                    st.bar_chart(
                        chart_df
                    )

                    # ==================================
                    # EXPLAIN SHAP DIRECTIONS
                    # ==================================

                    st.info(
                        "Positive SHAP Value: Increases "
                        "predicted cancellation risk.\n\n"
                        "Negative SHAP Value: Decreases "
                        "predicted cancellation risk."
                    )

                    st.caption(
                        "SHAP values are expressed in "
                        "model raw-score (log-odds) units, "
                        "not percentage points. "
                        "They explain model predictions, "
                        "not causal relationships."
                    )

                except Exception as error:

                    st.warning(
                        "Prediction completed, but SHAP "
                        f"explanation could not be displayed: "
                        f"{error}"
                    )

            else:

                st.info(
                    "SHAP Local Explanation is currently "
                    "available for CatBoost only. "
                    "You can still use this model for "
                    "cancellation prediction and "
                    "revenue at risk estimation."
                )


        except (ValueError, TypeError, KeyError) as error:

            st.error(
                f"Prediction failed: {error}"
            )



# ==========================================
# TAB 2: BOOKING PRIORITY RANKING
# ==========================================


# ==========================================
# STEP 29.3: TAB 2 - BOOKING PRIORITY RANKING
# ==========================================

with tab2:

    import pandas as pd
    from cp_functions import rank_bookings

    st.header("📋 Booking Priority Ranking")

    st.write(
        "Rank manually added hotel bookings "
        "based on their expected revenue at risk."
    )

    st.info(f"Selected Model: {selected_model}")

    # ======================================
    # 1. GET SAVED BOOKINGS
    # ======================================

    bookings = st.session_state.get(
        "ranking_bookings", []
    )

    st.metric(
        "Total Bookings Added",
        len(bookings)
    )

    # ======================================
    # 2. CHECK BOOKING LIST
    # ======================================

    if len(bookings) == 0:

        st.warning(
            "No bookings have been added yet. "
            "Go to Tab 1, enter booking information, "
            "and click 'Add Booking to Ranking List'."
        )

    else:

        # ==================================
        # 3. DISPLAY BOOKING LIST
        # ==================================

        st.subheader("Booking List")

        preview_data = []

        for booking in bookings:

            total_nights = (
                booking["stays_in_weekend_nights"]
                + booking["stays_in_week_nights"]
            )

            preview_data.append({
                "Booking ID": booking["booking_id"],
                "Hotel": booking["hotel"],
                "ADR": booking["adr"],
                "Total Nights": total_nights
            })

        preview_df = pd.DataFrame(preview_data)

        st.dataframe(
            preview_df,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # 4. RANK AND CLEAR BUTTONS
        # ==================================

        col1, col2 = st.columns(2)

        with col1:

            run_ranking = st.button(
                "📊 Rank Bookings",
                type="primary",
                use_container_width=True
            )

        with col2:

            clear_bookings = st.button(
                "🗑️ Clear Booking List",
                use_container_width=True
            )

        # ==================================
        # 5. CLEAR BOOKING LIST
        # ==================================

        if clear_bookings:

            st.session_state["ranking_bookings"] = []

            st.session_state["next_booking_id"] = 1

            st.session_state.pop(
                "ranking_results", None
            )

            st.rerun()

        # ==================================
        # 6. RUN PRIORITY RANKING
        # ==================================

        if run_ranking:

            try:

                with st.spinner(
                    "Calculating booking priorities..."
                ):

                    ranked_results = rank_bookings(
                        booking_data=pd.DataFrame(bookings),
                        model_name=selected_model
                    )

                # Save results across Streamlit reruns
                st.session_state["ranking_results"] = (
                    ranked_results
                )

                st.session_state["ranking_model"] = (
                    selected_model
                )

                st.session_state["ranking_booking_ids"] = [
                    booking["booking_id"]
                    for booking in bookings
                ]

            except (
                ValueError,
                TypeError,
                KeyError
            ) as error:

                st.error(
                    f"Booking ranking failed: {error}"
                )

        # ==================================
        # 7. DISPLAY VALID RANKING RESULTS
        # ==================================

        current_booking_ids = [
            booking["booking_id"]
            for booking in bookings
        ]

        results_are_current = (
            "ranking_results" in st.session_state
            and st.session_state.get(
                "ranking_model"
            ) == selected_model
            and st.session_state.get(
                "ranking_booking_ids"
            ) == current_booking_ids
        )

        if results_are_current:

            ranked_results = st.session_state[
                "ranking_results"
            ]

            st.success(
                "Booking Priority Ranking Completed!"
            )

            st.divider()

            # ==============================
            # 8. RANKING SUMMARY
            # ==============================

            st.subheader("Ranking Summary")

            total_bookings = len(ranked_results)

            high_risk_count = (
                ranked_results["Risk Level"]
                == "High Risk"
            ).sum()

            total_revenue_at_risk = (
                ranked_results[
                    "Expected Revenue at Risk"
                ].sum()
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Bookings",
                    total_bookings
                )

            with col2:

                st.metric(
                    "High Risk Bookings",
                    int(high_risk_count)
                )

            with col3:

                st.metric(
                    "Total Expected Revenue at Risk",
                    f"{total_revenue_at_risk:,.2f}"
                )

            # ==============================
            # 9. DISPLAY PRIORITY RANKING
            # ==============================

            st.subheader(
                "Booking Priority Ranking Results"
            )

            display_columns = [
                "Priority Rank",
                "Booking ID",
                "Cancellation Probability (%)",
                "Risk Level",
                "Estimated Booking Revenue",
                "Expected Revenue at Risk",
                "Prediction Status"
            ]

            st.dataframe(
                ranked_results[display_columns],
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Priority Rank 1 represents the booking "
                "with the highest expected revenue at risk."
            )

            st.caption(
                "Revenue values use the same currency "
                "as the entered ADR. Revenue at risk "
                "is an estimate of gross exposure, "
                "not a guaranteed financial loss."
            )




# ==========================================
# STEP 30.1: TAB 3 - MODEL PERFORMANCE
# ==========================================

with tab3:

    from cp_functions import get_model_performance

    st.header("📊 Model Performance & Reliability")

    st.write(
        "Compare the validation performance and "
        "probability reliability of four machine "
        "learning models."
    )

    st.info(
        "All results are based on the validation "
        "dataset. The final test dataset has "
        "not been used."
    )

    # ======================================
    # 1. LOAD SAVED MODEL PERFORMANCE
    # ======================================

    try:

        performance_df = get_model_performance()

        # ==================================
        # 2. DISPLAY MODEL COMPARISON
        # ==================================

        st.subheader("Model Performance Comparison")

        st.dataframe(
            performance_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Higher values are better for Accuracy, "
            "Precision, Recall, F1-score, ROC-AUC "
            "and PR-AUC. Lower values are better "
            "for Brier Score and Log Loss."
        )

        # ==================================
        # 3. IDENTIFY BEST MODELS
        # ==================================

        best_f1 = performance_df.loc[
            performance_df["F1-score"].idxmax()
        ]

        best_auc = performance_df.loc[
            performance_df["ROC-AUC"].idxmax()
        ]

        best_brier = performance_df.loc[
            performance_df["Brier Score"].idxmin()
        ]

        best_log_loss = performance_df.loc[
            performance_df["Log Loss"].idxmin()
        ]

        st.divider()

        st.subheader("Model Comparison Highlights")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Highest F1-score",
                best_f1["Model"],
                help=(
                    f"F1-score: {best_f1['F1-score']:.4f}"
                )
            )

            st.metric(
                "Lowest Brier Score",
                best_brier["Model"],
                help=(
                    f"Brier Score: "
                    f"{best_brier['Brier Score']:.4f}"
                )
            )

        with col2:

            st.metric(
                "Highest ROC-AUC",
                best_auc["Model"],
                help=(
                    f"ROC-AUC: {best_auc['ROC-AUC']:.4f}"
                )
            )

            st.metric(
                "Lowest Log Loss",
                best_log_loss["Model"],
                help=(
                    f"Log Loss: "
                    f"{best_log_loss['Log Loss']:.4f}"
                )
            )

        # ==================================
        # 4. SELECTED MODEL DETAILS
        # ==================================

        st.divider()

        st.subheader("Selected Model Performance")

        selected_performance = get_model_performance(
            model_name=selected_model
        )

        st.write(
            f"**Currently Selected Model:** "
            f"{selected_model}"
        )

        st.dataframe(
            selected_performance.round(4),
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # 5. INTERPRETATION
        # ==================================

        st.divider()

        st.subheader("Model Selection Interpretation")

        st.success(
            "CatBoost Tuned V2 is recommended "
            "for the cancellation risk dashboard "
            "because it achieved the best "
            "ROC-AUC, PR-AUC, Brier Score, "
            "and Log Loss on validation data."
        )

        st.info(
            "Random Forest Tuned V2 achieved "
            "the highest F1-score and Recall, "
            "making it a useful alternative "
            "when detecting more cancellations "
            "is the main priority."
        )

        st.caption(
            "These comparisons are based on "
            "validation results. They do not "
            "guarantee performance on new "
            "hotel booking data."
        )
        
        
        # ======================================
        # STEP 30.3: PROBABILITY CALIBRATION CURVES
        # ======================================

        from pathlib import Path

        st.divider()

        st.subheader("Probability Calibration Curves")

        st.write(
            "Calibration curves show how closely "
            "predicted cancellation probabilities "
            "match actual cancellation frequencies "
            "on the validation dataset."
        )

        # Locate the previously generated chart
        calibration_path = (
            Path(__file__).resolve().parent
            / "results"
            / "probability_calibration_curves.png"
        )

        if calibration_path.exists():

            st.image(
                str(calibration_path),
                caption=(
                    "Probability Calibration Curves "
                    "- Validation Dataset"
                ),
                use_container_width=True
            )

        else:

            st.warning(
                "Calibration curve image was not found "
                "in the results folder."
            )

        # ======================================
        # CALIBRATION INTERPRETATION
        # ======================================

        st.markdown("#### How to Interpret the Curves")

        st.info(
            "The diagonal reference line represents "
            "perfect calibration. Curves closer to "
            "this line indicate better agreement "
            "between predicted probabilities and "
            "observed cancellation frequencies."
        )

        st.success(
            "CatBoost Tuned V2 achieved the lowest "
            "Brier Score (0.1220) and Log Loss "
            "(0.3664) among the evaluated tuned "
            "models on the validation dataset."
        )

        st.caption(
            "The chart includes tuned model versions "
            "V1 and V2 for comparison. "
            "The selected dashboard versions are "
            "Logistic Regression V2, "
            "Random Forest V2, "
            "CatBoost V2, and FNN V1."
        )


    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        AssertionError
    ) as error:

        st.error(
            f"Unable to load model performance: {error}"
        )



# ==========================================
# DASHBOARD FOOTER
# ==========================================

st.divider()

st.caption(
    "Hotel Booking Analytics and Decision "
    "Support System Using Machine Learning"
)
