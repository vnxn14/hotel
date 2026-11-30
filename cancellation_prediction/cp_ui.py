


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from cp_functions import MODEL_FILES, predict_cancellation, calculate_revenue_at_risk, explain_prediction, rank_bookings, get_model_performance



# DASHBOARD CONFIGURATION
st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# DASHBOARD TITLE
st.title("🏨 Hotel Booking Cancellation Prediction")
st.write(
    "Machine Learning-Based Hotel Booking "
    "Cancellation Risk Prediction and Decision Support System"
)
st.divider()


# SIDEBAR: MODEL SELECTION
st.sidebar.header("⚙️ Model Settings")
model_options = list(MODEL_FILES.keys())
selected_model = st.sidebar.selectbox("Select Machine Learning Model", options=model_options, index=model_options.index("CatBoost"))



# CREATE THREE DASHBOARD TABS
tab1, tab2, tab3 = st.tabs([
    "🎯 Cancellation Risk Prediction",
    "📋 Booking Priority Ranking",
    "📊 Model Performance & Reliability"
])



# TAB 1 - BOOKING INPUT & PREDICTION

with tab1:

    st.header("🎯 Cancellation Risk Prediction")
    st.write("Enter hotel booking information to predict the cancellation probability and revenue at risk.")
    st.info(f"Selected Model: {selected_model}")



    # LOAD TRAINING FEATURE INFORMATION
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

            if "Unknown" not in options: options.append("Unknown")

            category_options[col] = options

        numeric_defaults = (X_train[numeric_features].median().to_dict())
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



    # CREATE BOOKING INPUT FORM
    st.subheader("Booking Information")
    st.caption(
        "Fields are pre-filled with an example from "
        "the training dataset. Edit them to describe "
        "the booking you want to evaluate."
    )

    with st.form("booking_prediction_form"):

        booking_inputs = {}


        # ORGANIZE BOOKING FEATURES
        advanced_features = {"historical_cancellation_rate", "weekend_stay_ratio"}

        standard_features = [
            feature for feature in feature_columns
            if feature not in advanced_features
        ]

        available_advanced_features = [
            feature for feature in feature_columns
            if feature in advanced_features
        ]



        # REUSABLE FEATURE INPUT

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

                booking_inputs[feature] = st.selectbox(label, options=options, index=default_index, key=f"booking_{feature}")


            # Numerical features
            else:

                if pd.isna(default_value):
                    default_value = numeric_defaults.get(feature, 0.0)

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




        # STANDARD BOOKING DETAILS
        st.markdown("#### Standard Booking Details")
        standard_columns = st.columns(3)

        for index, feature in enumerate(standard_features):

            with standard_columns[index % 3]:

                render_feature_input(feature)


        # ADVANCED / ENGINEERED FEATURES
        if available_advanced_features:

            with st.expander("🧠 Advanced / Engineered Features", expanded=False):

                st.caption(
                    "These features require additional "
                    "booking history or feature engineering. "
                    "The displayed values are examples "
                    "from the training dataset."
                )

                advanced_columns = st.columns(2)

                for index, feature in enumerate( available_advanced_features):
                    with advanced_columns[index % 2]:
                        render_feature_input(feature)



        # EXTRA BUSINESS INPUT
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



        # PREDICTION AND RANKING BUTTONS
        button_col1, button_col2 = st.columns(2)

        with button_col1:
            submitted = st.form_submit_button("🔍 Predict Cancellation Risk", type="primary", use_container_width=True)

        with button_col2:
            add_to_ranking = st.form_submit_button("➕ Add Booking to Ranking List", use_container_width=True)



    # STORE BOOKINGS FOR RANKING
    # Initialize booking list
    if "ranking_bookings" not in st.session_state:
        st.session_state["ranking_bookings"] = []


    if add_to_ranking:


        new_booking = booking_inputs.copy()     # Copy the 29 ML input features
        new_booking["adr"] = float(adr)     # Add extra revenue information


        if "next_booking_id" not in st.session_state:     # Generate a unique booking ID
            st.session_state["next_booking_id"] = 1

        booking_number = st.session_state["next_booking_id"]

        new_booking["booking_id"] = (f"BK-{booking_number:03d}")


        st.session_state["ranking_bookings"].append(new_booking)      # Store the booking

        st.session_state["next_booking_id"] += 1     # Update the next ID

        st.success(f"Booking BK-{booking_number:03d} added to Ranking List!")

    st.caption(f"Bookings in Ranking List: {len(st.session_state['ranking_bookings'])}")




    # DISPLAY PREDICTION RESULTS
    if submitted:

        booking_inputs["adr"] = adr

        try:

            result = calculate_revenue_at_risk(booking_data=booking_inputs, model_name=selected_model)
            prediction = result.iloc[0]
            st.success("Prediction Completed!")
            st.subheader("Prediction Results")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Cancellation Probability", f"{prediction['Cancellation Probability (%)']:.2f}%")

            with col2:
                st.metric("Risk Level", prediction["Risk Level"])

            with col3:
                st.metric(f"Expected Revenue at Risk", "{prediction['Expected Revenue at Risk']:,.2f}")

            st.write("**Prediction Status:**", prediction["Prediction Status"])
            st.write("**Estimated Booking Revenue:**", f"{prediction['Estimated Booking Revenue']:,.2f}")

            with st.expander("View Full Prediction Results"):
                st.dataframe(result, use_container_width=True,hide_index=True)

            st.caption(
                "Revenue is expressed in the same currency "
                "as the entered ADR. Revenue at risk is "
                "an estimate, not a guaranteed loss."
            )



            # STEP 27.3: SHAP LOCAL EXPLANATION UI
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
                    with st.spinner("Calculating SHAP explanation..."):
                        explanation = explain_prediction(booking_data=booking_inputs, model_name="CatBoost", top_n=10)

                    shap_df = explanation["SHAP Explanation"].copy()


                    # DISPLAY SHAP EXPLANATION TABLE
                    st.markdown("**Top 10 Features Affecting This Booking**")
                    display_df = shap_df[["Feature", "Feature Value", "SHAP Value", "Impact Direction"]].copy()
                    display_df["SHAP Value"] = (display_df["SHAP Value"].round(4))
                    st.dataframe(display_df, use_container_width=True, hide_index=True)


                    # DISPLAY SHAP BAR CHART
                    st.markdown("**Feature Contributions**")
                    chart_df = shap_df[["Feature", "SHAP Value"]].copy()
                    chart_df = chart_df.set_index("Feature")
                    st.bar_chart(chart_df)


                    # EXPLAIN SHAP DIRECTIONS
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
                    st.warning(f"Prediction completed, but SHAP explanation could not be displayed: {error}")

            else:
                st.info(
                    "SHAP Local Explanation is currently "
                    "available for CatBoost only. "
                    "You can still use this model for "
                    "cancellation prediction and "
                    "revenue at risk estimation."
                )

        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Prediction failed: {error}")




# TAB 2: BOOKING PRIORITY RANKING

with tab2:

    st.header("📋 Booking Priority Ranking")

    # GET SAVED BOOKINGS
    bookings = st.session_state.get("ranking_bookings", [])
    st.metric("Total Bookings Added", len(bookings))


    # CHECK BOOKING LIST
    if len(bookings) == 0:
        st.warning(
            "No bookings have been added yet. "
            "Go to Tab 1, enter booking information, "
            "and click 'Add Booking to Ranking List'."
        )

    else:

        # DISPLAY BOOKING LIST
        st.subheader("Booking List")
        preview_data = []

        for booking in bookings:
            total_nights = (booking["stays_in_weekend_nights"] + booking["stays_in_week_nights"])

            preview_data.append({
                "Booking ID": booking["booking_id"],
                "Hotel": booking["hotel"],
                "ADR": booking["adr"],
                "Total Nights": total_nights
            })

        preview_df = pd.DataFrame(preview_data)
        st.dataframe(preview_df, use_container_width=True, hide_index=True)



        # RANK AND CLEAR BUTTONS
        col1, col2 = st.columns(2)

        with col1:
            run_ranking = st.button("📊 Rank Bookings", type="primary", use_container_width=True)

        with col2:
            clear_bookings = st.button("🗑️ Clear Booking List", use_container_width=True)



        # CLEAR BOOKING LIST
        if clear_bookings:
            st.session_state["ranking_bookings"] = []
            st.session_state["next_booking_id"] = 1
            st.session_state.pop("ranking_results", None)

            st.rerun()


        # RUN PRIORITY RANKING
        if run_ranking:
            try:
                with st.spinner("Calculating booking priorities..."):
                    ranked_results = rank_bookings(booking_data=pd.DataFrame(bookings), model_name=selected_model)

                # Save results across Streamlit reruns
                st.session_state["ranking_results"] = (ranked_results)
                st.session_state["ranking_model"] = (selected_model)
                st.session_state["ranking_booking_ids"] = [
                    booking["booking_id"]
                    for booking in bookings
                ]

            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Booking ranking failed: {error}")


        # 7. DISPLAY VALID RANKING RESULTS
        current_booking_ids = [
            booking["booking_id"]
            for booking in bookings
        ]

        results_are_current = (
            "ranking_results" in st.session_state
            and st.session_state.get("ranking_model") == selected_model
            and st.session_state.get("ranking_booking_ids") == current_booking_ids
        )

        if results_are_current:
            ranked_results = st.session_state["ranking_results"]
            st.success("Booking Priority Ranking Completed!" )
            st.divider()


            # RANKING SUMMARY
            st.subheader("Ranking Summary")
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



            # DISPLAY PRIORITY RANKING
            st.subheader("Booking Priority Ranking Results")

            display_columns = [
                "Priority Rank",
                "Booking ID",
                "Cancellation Probability (%)",
                "Risk Level",
                "Estimated Booking Revenue",
                "Expected Revenue at Risk",
                "Prediction Status"
            ]

            st.dataframe(ranked_results[display_columns], use_container_width=True, hide_index=True)

            st.info("Priority Rank 1 represents the booking with the highest expected revenue at risk.")

            st.caption(
                "Revenue values use the same currency "
                "as the entered ADR. Revenue at risk "
                "is an estimate of gross exposure, "
                "not a guaranteed financial loss."
            )






# TAB 3 - MODEL PERFORMANCE

with tab3:

    st.header("📊 Model Performance & Reliability")

    try:
        # MODEL PERFORMANCE TABLE
        st.subheader("Model Performance Comparison")

        df = get_model_performance().drop(columns=["Version", "Brier Score", "Log Loss"])
        df = df.rename(columns={"F1-score": "F1", "PR-AUC (AP)": "PR-AUC"})

        higher_better = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]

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
        
        
        
        # ROC AND PRECISION-RECALL CURVES
        st.divider()
        st.subheader("ROC & Precision-Recall Curves")

        @st.cache_data(show_spinner=False)
        def get_curve_data():
            validation_path = Path(__file__).resolve().parent.parent / "processed_data" / "cp_validation.csv"
            validation_df = pd.read_csv(validation_path)

            X = validation_df.drop(columns=["is_canceled"])
            y = validation_df["is_canceled"].to_numpy()

            probabilities = {}

            for model in ["Logistic Regression", "Random Forest", "CatBoost", "FNN"]:
                result = predict_cancellation(X, model_name=model)
                probabilities[model] = result["Cancellation Probability"].to_numpy()

            return y, probabilities

        with st.spinner("Loading model curves..."):
            y_true, model_probabilities = get_curve_data()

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

        
        
        
        # DEFAULT VS TUNED COMPARISON
        st.divider()
        st.subheader("Default vs Tuned Model Performance")

        comparison_path = Path(__file__).resolve().parent / "results" / "default_vs_tuned_comparison.csv"
        comparison_df = pd.read_csv(comparison_path)

        models = ["Logistic Regression", "Random Forest", "CatBoost", "FNN"]
        metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC (AP)"]

        col1, col2 = st.columns(2)

        for i, model in enumerate(models):
            with [col1, col2][i % 2]:

                st.markdown(f"**{model}**")

                model_df = comparison_df[comparison_df["Model"] == model]
                table = model_df.set_index("Metric").loc[
                    metrics, ["Default", "Tuned / Selected"]
                ].T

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
        
        
        
        
        
        
        # CONFUSION MATRICES
        st.divider()
        st.subheader("Confusion Matrices")

        @st.cache_data(show_spinner=False)
        def get_confusion_matrix(model_name):
            validation_path = Path(__file__).resolve().parent.parent / "processed_data" / "cp_validation.csv"
            validation_df = pd.read_csv(validation_path)

            predictions = predict_cancellation(
                validation_df.drop(columns=["is_canceled"]),
                model_name=model_name
            )

            return confusion_matrix(
                validation_df["is_canceled"],
                predictions["Predicted Cancellation"],
                labels=[0, 1]
            )

        models = ["Logistic Regression", "Random Forest", "CatBoost", "FNN"]
        row1 = st.columns(2)
        row2 = st.columns(2)

        for column, model in zip(row1 + row2, models):
            with column:

                st.markdown(f"**{model}**")

                with st.spinner(f"Loading {model}..."):
                    cm = get_confusion_matrix(model)

                # Original order: [[TN, FP], [FN, TP]]
                tn, fp, fn, tp = cm.ravel()

                # Positive first, Negative second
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

                st.markdown(
                    styled_cm.to_html(),
                    unsafe_allow_html=True
                )
        
        
        
        # GLOBAL FEATURE IMPORTANCE
        st.divider()
        st.subheader("Global Feature Importance")
        st.caption("Permutation Feature Importance | Validation Dataset")

        @st.cache_data(show_spinner=False)
        def get_global_importance(model_name):

            # Use the same 600 validation bookings for all models
            validation_path = Path(__file__).resolve().parent.parent / "processed_data" / "cp_validation.csv"
            df = pd.read_csv(validation_path).sample(n=2000, random_state=42)

            X = df.drop(columns=["is_canceled"])
            y = df["is_canceled"]

            # Original model performance
            original_prob = predict_cancellation(X, model_name)["Cancellation Probability"]
            baseline_auc = roc_auc_score(y, original_prob)

            rng = np.random.default_rng(42)
            importance = []

            # Shuffle each feature and measure performance drop
            for feature in X.columns:
                auc_drops = []

                for _ in range(2):
                    X_shuffled = X.copy()
                    X_shuffled[feature] = rng.permutation(X[feature].to_numpy())

                    shuffled_prob = predict_cancellation(
                        X_shuffled, model_name
                    )["Cancellation Probability"]

                    auc_drops.append(
                        baseline_auc - roc_auc_score(y, shuffled_prob)
                    )

                importance.append({
                    "Feature": feature,
                    "Importance": np.mean(auc_drops)
                })

            return pd.DataFrame(importance).nlargest(10, "Importance")

        # Display four models in a 2x2 layout
        models = ["Logistic Regression", "Random Forest", "CatBoost", "FNN"]
        row1 = st.columns(2)
        row2 = st.columns(2)

        for column, model in zip(row1 + row2, models):
            with column:
                st.markdown(f"**{model}**")

                with st.spinner(f"Calculating {model} importance..."):
                    importance_df = get_global_importance(model)

                st.bar_chart(
                    importance_df.set_index("Feature")["Importance"],
                    horizontal=True,
                    height=350
                )
                
                
        
        

        
        
        

    except (FileNotFoundError, ValueError, KeyError, AssertionError) as error:
        st.error(f"Unable to load model performance: {error}")
