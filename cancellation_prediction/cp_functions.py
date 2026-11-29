
# ==========================================
# PHASE 3: HOTEL BOOKING DECISION FUNCTIONS
# ==========================================

import joblib

from pathlib import Path
from functools import lru_cache


# ==========================================
# STEP 20.1: MODEL CONFIGURATION AND LOADING
# ==========================================

project_root = Path(__file__).resolve().parent.parent

models_folder = (
    project_root / "cancellation_prediction" / "saved_models"
)

results_folder = (
    project_root / "cancellation_prediction" / "results"
)

THRESHOLD = 0.50


# Final selected model versions
MODEL_FILES = {
    "Logistic Regression": "lr_tuned_v2.joblib",
    "Random Forest": "rf_tuned_v2.joblib",
    "CatBoost": "catboost_tuned_v2.joblib",
    "FNN": "ann_selected_v1.keras"
}


# ==========================================
# LOAD SELECTED MODEL
# ==========================================

@lru_cache(maxsize=4)
def load_selected_model(model_name):

    # Check model name
    if model_name not in MODEL_FILES:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_FILES)}"
        )

    model_path = (
        models_folder / MODEL_FILES[model_name]
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    # ======================================
    # LOGISTIC REGRESSION AND RANDOM FOREST
    # ======================================

    if model_name in [
        "Logistic Regression",
        "Random Forest"
    ]:

        model = joblib.load(model_path)

        return {
            "model_name": model_name,
            "model_type": "sklearn",
            "model": model,
            "preprocessor": None
        }

    # ======================================
    # CATBOOST
    # ======================================

    elif model_name == "CatBoost":

        package = joblib.load(model_path)

        required_keys = [
            "model",
            "numeric_medians",
            "categorical_features",
            "feature_columns"
        ]

        for key in required_keys:
            if key not in package:
                raise KeyError(
                    f"Missing CatBoost package key: {key}"
                )

        return {
            "model_name": model_name,
            "model_type": "catboost",
            "model": package["model"],
            "preprocessor": package
        }

    # ======================================
    # FNN
    # ======================================

    elif model_name == "FNN":

        import tensorflow as tf

        preprocessor_path = (
            models_folder / "ann_preprocessor_v1.joblib"
        )

        if not preprocessor_path.exists():
            raise FileNotFoundError(
                f"FNN preprocessor not found: {preprocessor_path}"
            )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        preprocessor = joblib.load(
            preprocessor_path
        )

        return {
            "model_name": model_name,
            "model_type": "fnn",
            "model": model,
            "preprocessor": preprocessor
        }





# ==========================================
# STEP 20.2: CANCELLATION RISK PREDICTION
# ==========================================

import numpy as np
import pandas as pd


def predict_cancellation(
    booking_data,
    model_name="CatBoost"
):
    """
    Predict hotel booking cancellation probabilities.

    Parameters
    ----------
    booking_data : dict, list of dict, or DataFrame
        Booking information containing 29 features.

    model_name : str
        Logistic Regression, Random Forest,
        CatBoost, or FNN.

    Returns
    -------
    pd.DataFrame
        Model, cancellation probability,
        predicted cancellation status.
    """

    # ======================================
    # 1. PREPARE BOOKING INPUT
    # ======================================

    if isinstance(booking_data, dict):
        X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, list):
        X = pd.DataFrame(booking_data)

    elif isinstance(booking_data, pd.DataFrame):
        X = booking_data.copy()

    else:
        raise TypeError(
            "booking_data must be a dict, "
            "list of dicts, or pandas DataFrame."
        )

    if X.empty:
        raise ValueError(
            "Booking data cannot be empty."
        )

    # ======================================
    # 2. LOAD SELECTED MODEL
    # ======================================

    loaded = load_selected_model(model_name)

    model = loaded["model"]
    model_type = loaded["model_type"]
    preprocessor = loaded["preprocessor"]

    # ======================================
    # 3. IDENTIFY REQUIRED FEATURES
    # ======================================

    if model_type == "catboost":
        required_features = list(
            preprocessor["feature_columns"]
        )

    elif model_type == "fnn":
        required_features = list(
            preprocessor.feature_names_in_
        )

    else:
        required_features = list(
            model.feature_names_in_
        )

    # Check missing input features
    missing_features = [
        col for col in required_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing booking features: "
            + ", ".join(missing_features)
        )

    # Preserve training feature order
    X = X.loc[:, required_features].copy()

    # ======================================
    # 4. APPLY MODEL PREPROCESSING
    # ======================================

    if model_type == "catboost":

        categorical_features = set(
            preprocessor["categorical_features"]
        )

        numeric_medians = (
            preprocessor["numeric_medians"]
        )

        for col in required_features:

            if col in categorical_features:

                X[col] = (
                    X[col]
                    .fillna("Unknown")
                    .astype(str)
                )

            else:

                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

                if X[col].isna().any():

                    if col not in numeric_medians:
                        raise ValueError(
                            f"Missing numeric median: {col}"
                        )

                    X[col] = X[col].fillna(
                        numeric_medians[col]
                    )

        probabilities = model.predict_proba(
            X
        )[:, 1]

    elif model_type == "fnn":

        X_processed = preprocessor.transform(
            X
        ).astype("float32")

        probabilities = model.predict(
            X_processed,
            verbose=0
        ).ravel()

    else:

        # LR and RF pipelines already include preprocessing
        probabilities = model.predict_proba(
            X
        )[:, 1]

    # ======================================
    # 5. VALIDATE PREDICTIONS
    # ======================================

    probabilities = np.asarray(
        probabilities,
        dtype=float
    ).ravel()

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model returned invalid probabilities."
        )

    if np.any(
        (probabilities < 0) |
        (probabilities > 1)
    ):
        raise ValueError(
            "Predicted probabilities must "
            "be between 0 and 1."
        )

    # ======================================
    # 6. PREDICT CANCELLATION STATUS
    # ======================================

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # ======================================
    # 7. RETURN PREDICTION RESULTS
    # ======================================

    results = pd.DataFrame({
        "Model": model_name,
        "Cancellation Probability": probabilities,
        "Cancellation Probability (%)": (
            probabilities * 100
        ).round(2),
        "Predicted Cancellation": predictions,
        "Prediction Status": np.where(
            predictions == 1,
            "Likely to Cancel",
            "Unlikely to Cancel"
        )
    })

    return results




# ==========================================
# STEP 20.3: TEST CANCELLATION PREDICTION
# ==========================================

def test_cancellation_prediction():

    print("\nSTEP 20.3: Test Cancellation Prediction")

    # ======================================
    # 1. LOAD VALIDATION DATA
    # ======================================

    validation_path = (
        project_root / "processed_data" / "cp_validation.csv"
    )

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    validation_df = pd.read_csv(validation_path)

    # Select one real booking
    booking = validation_df.drop(
        columns=["is_canceled"]
    ).iloc[[0]].copy()

    actual_status = int(
        validation_df["is_canceled"].iloc[0]
    )

    # Check number of features
    assert booking.shape[1] == 29, (
        "Expected 29 booking features."
    )

    print("\nBooking Information:")
    print("Number of Features:", booking.shape[1])

    print(
        "Actual Cancellation:",
        "Canceled" if actual_status == 1 else "Not Canceled"
    )

    # ======================================
    # 2. TEST ALL FOUR MODELS
    # ======================================

    test_results = []

    for model_name in MODEL_FILES:

        print(f"\nTesting {model_name}...", flush=True)

        result = predict_cancellation(
            booking_data=booking,
            model_name=model_name
        )

        # Check returned results
        assert len(result) == 1

        probability = float(
            result["Cancellation Probability"].iloc[0]
        )

        predicted_status = int(
            result["Predicted Cancellation"].iloc[0]
        )

        assert 0 <= probability <= 1

        assert predicted_status == int(
            probability >= THRESHOLD
        )

        test_results.append({
            "Model": model_name,
            "Cancellation Probability (%)": round(
                probability * 100, 2
            ),
            "Predicted Cancellation": predicted_status,
            "Prediction Status": result[
                "Prediction Status"
            ].iloc[0],
            "Actual Cancellation": actual_status
        })

        print("Prediction Successful!")

    # ======================================
    # 3. DISPLAY COMPARISON
    # ======================================

    test_df = pd.DataFrame(test_results)

    print("\n==========================================")
    print("CANCELLATION PREDICTION TEST RESULTS")
    print("==========================================")

    print(
        test_df.to_string(index=False)
    )

    print("\nAll Four Models Tested Successfully!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")







# ==========================================
# STEP 21.1: RISK LEVEL CLASSIFICATION
# ==========================================

def classify_risk_level(
    cancellation_probability,
    low_threshold=0.30,
    high_threshold=0.70
):
    """
    Classify cancellation probability into
    Low, Medium, or High Risk.

    Parameters
    ----------
    cancellation_probability : float
        Probability between 0 and 1.

    low_threshold : float
        Upper boundary for Low Risk.

    high_threshold : float
        Lower boundary for High Risk.

    Returns
    -------
    str
        Low Risk, Medium Risk, or High Risk.
    """

    # Validate thresholds
    if not (0 < low_threshold < high_threshold < 1):
        raise ValueError(
            "Thresholds must satisfy "
            "0 < low_threshold < high_threshold < 1."
        )

    # Validate probability
    probability = float(cancellation_probability)

    if not np.isfinite(probability):
        raise ValueError(
            "Cancellation probability must be finite."
        )

    if not 0 <= probability <= 1:
        raise ValueError(
            "Cancellation probability must be "
            "between 0 and 1."
        )

    # Classify risk level
    if probability < low_threshold:
        return "Low Risk"

    elif probability < high_threshold:
        return "Medium Risk"

    else:
        return "High Risk"











# ==========================================
# STEP 21.2: TEST RISK LEVEL CLASSIFICATION
# ==========================================

def test_risk_level_classification():

    print("\nSTEP 21.2: Test Risk Level Classification")

    # ======================================
    # 1. TEST RISK LEVEL BOUNDARIES
    # ======================================

    test_cases = [
        (0.00, "Low Risk"),
        (0.20, "Low Risk"),
        (0.2999, "Low Risk"),
        (0.30, "Medium Risk"),
        (0.50, "Medium Risk"),
        (0.6999, "Medium Risk"),
        (0.70, "High Risk"),
        (0.85, "High Risk"),
        (1.00, "High Risk")
    ]

    test_results = []

    for probability, expected in test_cases:

        actual = classify_risk_level(
            probability
        )

        assert actual == expected, (
            f"Failed for probability {probability}: "
            f"Expected {expected}, got {actual}"
        )

        test_results.append({
            "Probability (%)": round(
                probability * 100, 2
            ),
            "Expected Risk": expected,
            "Actual Risk": actual,
            "Result": "Passed"
        })

    print("\nRisk Level Boundary Tests:")

    print(
        pd.DataFrame(test_results).to_string(
            index=False
        )
    )

    # ======================================
    # 2. TEST INVALID PROBABILITIES
    # ======================================

    invalid_probabilities = [
        -0.10,
        1.10,
        np.nan,
        np.inf
    ]

    for probability in invalid_probabilities:

        try:
            classify_risk_level(probability)

        except ValueError:
            print(
                f"Invalid Probability {probability}: "
                "Correctly Rejected"
            )

        else:
            raise AssertionError(
                f"Invalid probability was accepted: "
                f"{probability}"
            )

    # ======================================
    # 3. TEST WITH REAL BOOKING PREDICTION
    # ======================================

    validation_path = (
        project_root / "processed_data" / "cp_validation.csv"
    )

    validation_df = pd.read_csv(
        validation_path
    )

    booking = validation_df.drop(
        columns=["is_canceled"]
    ).iloc[[0]]

    prediction = predict_cancellation(
        booking_data=booking,
        model_name="CatBoost"
    )

    prediction["Risk Level"] = (
        prediction["Cancellation Probability"]
        .apply(classify_risk_level)
    )

    print("\nReal Booking Prediction + Risk Level:")

    print(
        prediction.to_string(index=False)
    )

    print("\nAll Risk Level Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")














# ==========================================
# STEP 22.1: SHAP LOCAL EXPLANATION
# ==========================================

def explain_prediction(
    booking_data,
    model_name="CatBoost",
    top_n=10
):
    """
    Explain a single booking prediction using SHAP.

    Currently supports CatBoost.
    Other models will be added later.
    """

    from catboost import Pool

    # ======================================
    # 1. VALIDATE MODEL AND INPUT
    # ======================================

    if model_name != "CatBoost":
        raise NotImplementedError(
            "SHAP explanation currently supports "
            "CatBoost only."
        )

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError(
            "top_n must be a positive integer."
        )

    if isinstance(booking_data, dict):
        X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, pd.DataFrame):
        X = booking_data.copy()

    else:
        raise TypeError(
            "booking_data must be a dictionary "
            "or pandas DataFrame."
        )

    if len(X) != 1:
        raise ValueError(
            "SHAP Local Explanation requires "
            "exactly one booking."
        )

    # ======================================
    # 2. LOAD SELECTED CATBOOST MODEL
    # ======================================

    loaded = load_selected_model(model_name)

    model = loaded["model"]
    package = loaded["preprocessor"]

    required_features = list(
        package["feature_columns"]
    )

    categorical_features = list(
        package["categorical_features"]
    )

    numeric_medians = package["numeric_medians"]

    missing_features = [
        col for col in required_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing booking features: "
            + ", ".join(missing_features)
        )

    X = X.loc[:, required_features].copy()

    # ======================================
    # 3. APPLY SAVED PREPROCESSING
    # ======================================

    for col in required_features:

        if col in categorical_features:

            X[col] = (
                X[col]
                .fillna("Unknown")
                .astype(str)
            )

        else:

            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

            if X[col].isna().any():

                if col not in numeric_medians:
                    raise ValueError(
                        f"Missing numeric median: {col}"
                    )

                X[col] = X[col].fillna(
                    numeric_medians[col]
                )

    # ======================================
    # 4. CALCULATE SHAP VALUES
    # ======================================

    pool = Pool(
        data=X,
        cat_features=categorical_features
    )

    shap_values = np.asarray(
        model.get_feature_importance(
            data=pool,
            type="ShapValues"
        )
    )

    # Last column contains the expected value
    feature_shap_values = shap_values[0, :-1]

    expected_value = float(
        shap_values[0, -1]
    )

    # Get actual predicted probability
    probability = float(
        model.predict_proba(pool)[0, 1]
    )

    # ======================================
    # 5. IDENTIFY IMPORTANT FEATURES
    # ======================================

    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][col])
            for col in required_features
        ],
        "SHAP Value": feature_shap_values
    })

    explanation_df["Absolute Impact"] = (
        explanation_df["SHAP Value"].abs()
    )

    explanation_df["Impact Direction"] = np.where(
        explanation_df["SHAP Value"] > 0,
        "Increases Cancellation Risk",
        np.where(
            explanation_df["SHAP Value"] < 0,
            "Decreases Cancellation Risk",
            "No Impact"
        )
    )

    # Rank by absolute SHAP impact
    explanation_df = (
        explanation_df.sort_values(
            by="Absolute Impact",
            ascending=False
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    # ======================================
    # 6. RETURN SHAP EXPLANATION
    # ======================================

    return {
        "Model": model_name,
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }






# ==========================================
# STEP 22.2: TEST SHAP LOCAL EXPLANATION
# ==========================================

def test_shap_local_explanation():

    from scipy.special import expit

    print("\nSTEP 22.2: Test SHAP Local Explanation")

    # ======================================
    # 1. LOAD REAL VALIDATION BOOKING
    # ======================================

    validation_path = (
        project_root / "processed_data" / "cp_validation.csv"
    )

    validation_df = pd.read_csv(
        validation_path
    )

    booking = validation_df.drop(
        columns=["is_canceled"]
    ).iloc[[0]].copy()

    actual_status = int(
        validation_df["is_canceled"].iloc[0]
    )

    print("\nBooking Information:")
    print("Number of Features:", booking.shape[1])
    print("Actual Cancellation:", actual_status)

    # ======================================
    # 2. GET CATBOOST PREDICTION
    # ======================================

    prediction = predict_cancellation(
        booking_data=booking,
        model_name="CatBoost"
    )

    predicted_probability = float(
        prediction["Cancellation Probability"].iloc[0]
    )

    print(
        "\nCancellation Probability:",
        f"{predicted_probability * 100:.2f}%"
    )

    # ======================================
    # 3. CALCULATE ALL 29 SHAP VALUES
    # ======================================

    explanation = explain_prediction(
        booking_data=booking,
        model_name="CatBoost",
        top_n=29
    )

    shap_df = explanation["SHAP Explanation"]

    assert len(shap_df) == 29, (
        "Expected SHAP values for 29 features."
    )

    assert shap_df["Feature"].is_unique, (
        "Duplicate features found."
    )

    assert np.isfinite(
        shap_df["SHAP Value"].to_numpy()
    ).all(), "Invalid SHAP values."

    print("\nSHAP Features:", len(shap_df))

    # ======================================
    # 4. CHECK SHAP PREDICTION CONSISTENCY
    # ======================================

    shap_probability = float(
        explanation["Cancellation Probability"]
    )

    assert np.isclose(
        predicted_probability,
        shap_probability,
        atol=1e-6,
        rtol=0
    ), "Prediction and SHAP probabilities do not match."

    # CatBoost SHAP values are in raw-score units
    expected_value = float(
        explanation["Expected Value"]
    )

    total_shap_value = float(
        shap_df["SHAP Value"].sum()
    )

    reconstructed_raw_score = (
        expected_value + total_shap_value
    )

    # Convert raw score to probability
    reconstructed_probability = float(
        expit(reconstructed_raw_score)
    )

    assert np.isclose(
        reconstructed_probability,
        predicted_probability,
        atol=1e-6,
        rtol=0
    ), "SHAP reconstruction does not match prediction."

    print("\nSHAP Reconstruction Check:")
    print("Expected Value:", round(expected_value, 6))
    print("Sum of SHAP Values:", round(total_shap_value, 6))
    print("Raw Score:", round(reconstructed_raw_score, 6))

    print(
        "Reconstructed Probability:",
        round(reconstructed_probability, 6)
    )

    print(
        "Original Probability:",
        round(predicted_probability, 6)
    )

    print("SHAP Reconstruction: Passed!")

    # ======================================
    # 5. CHECK IMPACT DIRECTIONS
    # ======================================

    for _, row in shap_df.iterrows():

        shap_value = float(row["SHAP Value"])
        direction = row["Impact Direction"]

        if shap_value > 0:
            expected_direction = (
                "Increases Cancellation Risk"
            )

        elif shap_value < 0:
            expected_direction = (
                "Decreases Cancellation Risk"
            )

        else:
            expected_direction = "No Impact"

        assert direction == expected_direction, (
            f"Incorrect SHAP direction: {row['Feature']}"
        )

    print("\nSHAP Impact Directions: Passed!")

    # ======================================
    # 6. DISPLAY TOP 10 IMPORTANT FEATURES
    # ======================================

    print("\nTop 10 Features Affecting This Booking:")

    display_columns = [
        "Feature",
        "Feature Value",
        "SHAP Value",
        "Impact Direction"
    ]

    print(
        shap_df[display_columns]
        .head(10)
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ======================================
    # 7. TEST RISK LEVEL INTEGRATION
    # ======================================

    risk_level = classify_risk_level(
        predicted_probability
    )

    print("\nFinal Booking Explanation:")
    print("Model: CatBoost")
    print(
        "Cancellation Probability:",
        f"{predicted_probability * 100:.2f}%"
    )
    print("Risk Level:", risk_level)

    print("\nAll SHAP Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")




# ==========================================
# STEP 23.1: REVENUE AT RISK ESTIMATION
# ==========================================

def calculate_revenue_at_risk(
    booking_data,
    model_name="CatBoost"
):
    """
    Estimate gross room revenue exposed to
    booking cancellation risk.

    Expected Revenue at Risk =
        ADR * Total Nights * Cancellation Probability

    Supports one or multiple bookings.
    """

    # ======================================
    # 1. PREPARE BOOKING DATA
    # ======================================

    if isinstance(booking_data, dict):
        X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, list):
        X = pd.DataFrame(booking_data)

    elif isinstance(booking_data, pd.DataFrame):
        X = booking_data.copy()

    else:
        raise TypeError(
            "booking_data must be a dictionary, "
            "list of dictionaries, or DataFrame."
        )

    if X.empty:
        raise ValueError(
            "Booking data cannot be empty."
        )

    # ======================================
    # 2. CHECK REVENUE FEATURES
    # ======================================

    revenue_features = [
        "adr",
        "stays_in_weekend_nights",
        "stays_in_week_nights"
    ]

    missing_features = [
        col for col in revenue_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing revenue features: "
            + ", ".join(missing_features)
        )

    # Convert revenue features to numeric values
    for col in revenue_features:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        values = X[col].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid numeric values in {col}."
            )

        if (values < 0).any():
            raise ValueError(
                f"{col} cannot contain negative values."
            )

    # ======================================
    # 3. CALCULATE BOOKING REVENUE
    # ======================================

    total_nights = (
        X["stays_in_weekend_nights"]
        + X["stays_in_week_nights"]
    ).to_numpy(dtype=float)

    adr = X["adr"].to_numpy(dtype=float)

    booking_revenue = adr * total_nights

    # ======================================
    # 4. GET CANCELLATION PREDICTION
    # ======================================

    prediction = predict_cancellation(
        booking_data=X,
        model_name=model_name
    )

    probabilities = prediction[
        "Cancellation Probability"
    ].to_numpy(dtype=float)

    # ======================================
    # 5. CALCULATE EXPECTED REVENUE AT RISK
    # ======================================

    revenue_at_risk = (
        booking_revenue * probabilities
    )

    # ======================================
    # 6. RETURN RESULTS
    # ======================================

    results = prediction.copy()

    results["ADR"] = adr

    results["Total Nights"] = total_nights

    results["Estimated Booking Revenue"] = (
        booking_revenue.round(2)
    )

    results["Expected Revenue at Risk"] = (
        revenue_at_risk.round(2)
    )

    results["Risk Level"] = (
        results["Cancellation Probability"]
        .apply(classify_risk_level)
    )

    return results




# ==========================================
# STEP 23.2: TEST REVENUE AT RISK ESTIMATION
# ==========================================

def test_revenue_at_risk():

    print("\nSTEP 23.2: Test Revenue at Risk")

    # ======================================
    # 1. LOAD VALIDATION BOOKINGS
    # ======================================

    validation_path = (
        project_root / "processed_data" / "cp_validation.csv"
    )

    validation_df = pd.read_csv(
        validation_path
    )

    X_val = validation_df.drop(
        columns=["is_canceled"]
    )

    # Select one real booking
    booking = X_val.iloc[[0]].copy()
    booking["adr"] = 150.0

    # ======================================
    # 2. TEST SINGLE BOOKING
    # ======================================

    result = calculate_revenue_at_risk(
        booking_data=booking,
        model_name="CatBoost"
    )

    assert len(result) == 1

    print("\nSingle Booking Revenue at Risk:")

    print(
        result.to_string(
            index=False
        )
    )

    # ======================================
    # 3. VERIFY REVENUE FORMULA
    # ======================================

    adr = float(
        booking["adr"].iloc[0]
    )

    total_nights = float(
        booking["stays_in_weekend_nights"].iloc[0]
        + booking["stays_in_week_nights"].iloc[0]
    )

    probability = float(
        result["Cancellation Probability"].iloc[0]
    )

    expected_booking_revenue = (
        adr * total_nights
    )

    expected_revenue_at_risk = (
        expected_booking_revenue * probability
    )

    actual_booking_revenue = float(
        result["Estimated Booking Revenue"].iloc[0]
    )

    actual_revenue_at_risk = float(
        result["Expected Revenue at Risk"].iloc[0]
    )

    assert np.isclose(
        actual_booking_revenue,
        expected_booking_revenue,
        atol=0.01
    ), "Booking revenue calculation is incorrect."

    assert np.isclose(
        actual_revenue_at_risk,
        expected_revenue_at_risk,
        atol=0.01
    ), "Revenue at Risk calculation is incorrect."

    print("\nRevenue Formula Verification:")
    print("ADR:", round(adr, 2))
    print("Total Nights:", total_nights)
    print("Booking Revenue:", round(expected_booking_revenue, 2))
    print("Cancellation Probability:", round(probability, 4))
    print("Expected Revenue at Risk:", round(expected_revenue_at_risk, 2))

    print("\nRevenue Calculation: Passed!")

    # ======================================
    # 4. TEST MULTIPLE BOOKINGS
    # ======================================

    multiple_bookings = X_val.iloc[:3].copy()
    multiple_bookings["adr"] = [150.0, 180.0, 200.0]

    multiple_results = calculate_revenue_at_risk(
        booking_data=multiple_bookings,
        model_name="CatBoost"
    )

    assert len(multiple_results) == 3

    expected_values = (
        multiple_results["Estimated Booking Revenue"]
        * multiple_results["Cancellation Probability"]
    )

    assert np.allclose(
        multiple_results["Expected Revenue at Risk"],
        expected_values,
        atol=0.01
    ), "Multiple booking calculations are incorrect."

    print("\nMultiple Booking Results:")

    print(
        multiple_results[
            [
                "Cancellation Probability (%)",
                "Total Nights",
                "Estimated Booking Revenue",
                "Expected Revenue at Risk",
                "Risk Level"
            ]
        ].to_string(index=False)
    )

    print("\nMultiple Booking Test: Passed!")

    # ======================================
    # 5. TEST ZERO-NIGHT BOOKING
    # ======================================

    zero_night_booking = booking.copy()

    zero_night_booking["stays_in_weekend_nights"] = 0
    zero_night_booking["stays_in_week_nights"] = 0

    zero_result = calculate_revenue_at_risk(
        booking_data=zero_night_booking,
        model_name="CatBoost"
    )

    assert zero_result[
        "Estimated Booking Revenue"
    ].iloc[0] == 0

    assert zero_result[
        "Expected Revenue at Risk"
    ].iloc[0] == 0

    print("\nZero-Night Booking Test: Passed!")

    # ======================================
    # 6. TEST INVALID REVENUE INPUTS
    # ======================================

    invalid_cases = [
        ("adr", -100),
        ("adr", np.nan),
        ("adr", np.inf),
        ("stays_in_weekend_nights", -1),
        ("stays_in_week_nights", -1)
    ]

    for column, invalid_value in invalid_cases:

        invalid_booking = booking.copy()
        invalid_booking[column] = invalid_value

        try:
            calculate_revenue_at_risk(
                booking_data=invalid_booking,
                model_name="CatBoost"
            )

        except ValueError:
            print(
                f"Invalid {column}={invalid_value}: "
                "Correctly Rejected"
            )

        else:
            raise AssertionError(
                f"Invalid value accepted: "
                f"{column}={invalid_value}"
            )

    print("\nAll Revenue at Risk Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")





# ==========================================
# STEP 24.1: BOOKING PRIORITY RANKING
# ==========================================

def rank_bookings(
    booking_data,
    model_name="CatBoost"
):
    """
    Rank hotel bookings by expected revenue at risk.

    Priority ranking:
    1. Higher Expected Revenue at Risk
    2. Higher Cancellation Probability
    3. Original Booking Order

    Rank 1 = Highest Priority

    Supports one or multiple bookings.
    """

    # ======================================
    # 1. PREPARE BOOKING DATA
    # ======================================

    if isinstance(booking_data, dict):
        X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, list):
        X = pd.DataFrame(booking_data)

    elif isinstance(booking_data, pd.DataFrame):
        X = booking_data.copy()

    else:
        raise TypeError(
            "booking_data must be a dictionary, "
            "list of dictionaries, or DataFrame."
        )

    if X.empty:
        raise ValueError(
            "Booking data cannot be empty."
        )

    # ======================================
    # 2. CALCULATE REVENUE AT RISK
    # ======================================

    results = calculate_revenue_at_risk(
        booking_data=X,
        model_name=model_name
    )

    # ======================================
    # 3. PRESERVE ORIGINAL BOOKING NUMBERS
    # ======================================

    results.insert(
        0,
        "Booking Number",
        np.arange(1, len(results) + 1)
    )

    # Preserve optional business booking ID
    if "booking_id" in X.columns:

        results.insert(
            1,
            "Booking ID",
            X["booking_id"].to_numpy()
        )

    # ======================================
    # 4. CALCULATE PRIORITY SCORE
    # ======================================

    # Use unrounded values to rank accurately
    results["_priority_score"] = (
        results["ADR"].to_numpy(dtype=float)
        * results["Total Nights"].to_numpy(dtype=float)
        * results[
            "Cancellation Probability"
        ].to_numpy(dtype=float)
    )

    # ======================================
    # 5. RANK BOOKINGS
    # ======================================

    results = results.sort_values(
        by=[
            "_priority_score",
            "Cancellation Probability",
            "Booking Number"
        ],
        ascending=[
            False,
            False,
            True
        ],
        kind="mergesort"
    ).reset_index(drop=True)

    # ======================================
    # 6. ASSIGN PRIORITY RANK
    # ======================================

    results.insert(
        0,
        "Priority Rank",
        np.arange(1, len(results) + 1)
    )

    # Remove temporary calculation column
    results = results.drop(
        columns=["_priority_score"]
    )

    # ======================================
    # 7. RETURN RANKED BOOKINGS
    # ======================================

    return results







# ==========================================
# STEP 24.2: TEST BOOKING PRIORITY RANKING
# ==========================================

def test_booking_priority_ranking():

    print("\nSTEP 24.2: Test Booking Priority Ranking")

    # ======================================
    # 1. LOAD REAL VALIDATION BOOKINGS
    # ======================================

    validation_path = (
        project_root / "processed_data" / "cp_validation.csv"
    )

    validation_df = pd.read_csv(validation_path)

    bookings = validation_df.drop(
        columns=["is_canceled"]
    ).iloc[:3].copy()

    # Sample business inputs for testing
    bookings["adr"] = [150.0, 180.0, 200.0]

    # Add example booking identifiers
    bookings["booking_id"] = [
        "BK-001",
        "BK-002",
        "BK-003"
    ]

    # ======================================
    # 2. RANK MULTIPLE BOOKINGS
    # ======================================

    ranked = rank_bookings(
        booking_data=bookings,
        model_name="CatBoost"
    )

    assert len(ranked) == 3

    print("\nBooking Priority Ranking Results:")

    display_columns = [
        "Priority Rank",
        "Booking ID",
        "Cancellation Probability (%)",
        "Estimated Booking Revenue",
        "Expected Revenue at Risk",
        "Risk Level"
    ]

    print(
        ranked[display_columns].to_string(
            index=False
        )
    )

    # ======================================
    # 3. VERIFY PRIORITY RANK
    # ======================================

    assert ranked["Priority Rank"].tolist() == [
        1, 2, 3
    ], "Priority ranks are incorrect."

    # Recalculate unrounded revenue at risk
    priority_scores = (
        ranked["ADR"].to_numpy(dtype=float)
        * ranked["Total Nights"].to_numpy(dtype=float)
        * ranked[
            "Cancellation Probability"
        ].to_numpy(dtype=float)
    )

    # Higher revenue exposure must appear first
    assert np.all(
        np.diff(priority_scores) <= 1e-10
    ), "Bookings are not ranked correctly."

    print("\nPriority Ranking Order: Passed!")

    # ======================================
    # 4. VERIFY BOOKING IDENTIFIERS
    # ======================================

    original_ids = set(bookings["booking_id"])

    ranked_ids = set(ranked["Booking ID"])

    assert original_ids == ranked_ids, (
        "Booking IDs were lost during ranking."
    )

    for _, row in ranked.iterrows():

        original_booking = bookings.loc[
            bookings["booking_id"] == row["Booking ID"]
        ].iloc[0]

        assert np.isclose(
            row["ADR"],
            original_booking["adr"]
        ), "Booking ID and ADR do not match."

    print("Booking ID Preservation: Passed!")

    # ======================================
    # 5. VERIFY REVENUE FORMULA
    # ======================================

    expected_revenue_at_risk = (
        ranked["Estimated Booking Revenue"]
        * ranked["Cancellation Probability"]
    )

    assert np.allclose(
        ranked["Expected Revenue at Risk"],
        expected_revenue_at_risk,
        atol=0.01
    ), "Revenue at Risk values are incorrect."

    print("Revenue Formula Consistency: Passed!")

    # ======================================
    # 6. TEST IDENTICAL BOOKING TIES
    # ======================================

    same_booking = bookings.iloc[[0]].copy()

    identical_bookings = pd.concat(
        [same_booking] * 3,
        ignore_index=True
    )

    identical_bookings["booking_id"] = [
        "TIE-001",
        "TIE-002",
        "TIE-003"
    ]

    tied_results = rank_bookings(
        booking_data=identical_bookings,
        model_name="CatBoost"
    )

    # Equal scores and probabilities must
    # preserve the original booking order
    assert tied_results["Booking ID"].tolist() == [
        "TIE-001",
        "TIE-002",
        "TIE-003"
    ], "Identical booking tie order is incorrect."

    print("Identical Booking Tie Test: Passed!")

    # ======================================
    # 7. TEST ZERO REVENUE TIES
    # ======================================

    zero_revenue_bookings = bookings.copy()

    zero_revenue_bookings["adr"] = 0.0

    zero_results = rank_bookings(
        booking_data=zero_revenue_bookings,
        model_name="CatBoost"
    )

    assert (
        zero_results["Expected Revenue at Risk"] == 0
    ).all(), "Zero revenue calculation failed."

    # When revenue exposure is equal,
    # higher cancellation probability ranks first
    sorted_probabilities = zero_results[
        "Cancellation Probability"
    ].to_numpy(dtype=float)

    assert np.all(
        np.diff(sorted_probabilities) <= 1e-10
    ), "Probability tie-breaker is incorrect."

    print("Zero Revenue Tie Test: Passed!")

    # ======================================
    # 8. DISPLAY FINAL STATUS
    # ======================================

    print("\nAll Booking Priority Ranking Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")






# ==========================================
# STEP 25.1: MODEL PERFORMANCE & RELIABILITY
# ==========================================

def get_model_performance(model_name=None):
    """
    Load validation performance and probability
    reliability metrics for selected ML models.

    Parameters
    ----------
    model_name : str or None
        None returns all four models.
        Otherwise returns the selected model.

    Returns
    -------
    pd.DataFrame
        Model version, classification metrics,
        ranking metrics, Brier Score and Log Loss.
    """

    # ======================================
    # 1. IDENTIFY RESULT FILES
    # ======================================

    performance_path = (
        results_folder / "overall_model_comparison.csv"
    )

    reliability_path = (
        results_folder / "probability_calibration_metrics.csv"
    )

    for path in [performance_path, reliability_path]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required results file not found: {path}"
            )

    # ======================================
    # 2. LOAD VALIDATION RESULTS
    # ======================================

    performance_df = pd.read_csv(
        performance_path
    )

    reliability_df = pd.read_csv(
        reliability_path
    )

    # ======================================
    # 3. IDENTIFY SELECTED MODEL VERSIONS
    # ======================================

    model_prefixes = {
        "Logistic Regression": "LR",
        "Random Forest": "RF",
        "CatBoost": "CatBoost",
        "FNN": "FNN"
    }

    # Check that all four selected models exist
    assert set(performance_df["Model"]) == set(
        MODEL_FILES.keys()
    ), "Selected model comparison is incomplete."

    assert performance_df["Model"].is_unique, (
        "Duplicate models in performance results."
    )

    # Generate labels that match calibration results
    # Example: Random Forest + Tuned V2 -> RF V2
    calibration_names = []

    for _, row in performance_df.iterrows():

        name = row["Model"]
        version = str(row["Version"]).split()[-1]

        if version not in ["V1", "V2"]:
            raise ValueError(
                f"Unexpected model version: {row['Version']}"
            )

        calibration_names.append(
            f"{model_prefixes[name]} {version}"
        )

    performance_df["Calibration Model"] = (
        calibration_names
    )

    # ======================================
    # 4. MERGE PROBABILITY RELIABILITY
    # ======================================

    required_reliability_columns = [
        "Model",
        "Brier Score",
        "Log Loss"
    ]

    reliability_selected = reliability_df[
        required_reliability_columns
    ].copy()

    reliability_selected = reliability_selected.rename(
        columns={"Model": "Calibration Model"}
    )

    if reliability_selected["Calibration Model"].duplicated().any():
        raise ValueError(
            "Duplicate probability reliability records."
        )

    combined_df = performance_df.merge(
        reliability_selected,
        on="Calibration Model",
        how="left",
        validate="one_to_one"
    )

    # ======================================
    # 5. CHECK FINAL METRICS
    # ======================================

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC (AP)",
        "Brier Score",
        "Log Loss"
    ]

    if combined_df[metric_columns].isna().any().any():
        raise ValueError(
            "Missing performance or reliability metrics."
        )

    # ======================================
    # 6. RETURN FINAL COMPARISON
    # ======================================

    output_columns = [
        "Model",
        "Version",
        *metric_columns
    ]

    combined_df = combined_df[
        output_columns
    ].copy()

    if model_name is not None:

        if model_name not in MODEL_FILES:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        combined_df = combined_df[
            combined_df["Model"] == model_name
        ].copy()

    return combined_df.reset_index(drop=True)







# ==========================================
# STEP 25.2: TEST MODEL PERFORMANCE & RELIABILITY
# ==========================================

def test_model_performance():

    print("\nSTEP 25.2: Test Model Performance & Reliability")

    # ======================================
    # 1. LOAD ALL SELECTED MODELS
    # ======================================

    performance = get_model_performance()

    assert len(performance) == 4, (
        "Expected four selected models."
    )

    assert performance["Model"].is_unique, (
        "Duplicate model names found."
    )

    assert set(performance["Model"]) == set(
        MODEL_FILES.keys()
    ), "Selected model names are incorrect."

    print("\nAll Four Models Loaded: Passed!")

    # ======================================
    # 2. VERIFY SELECTED VERSIONS
    # ======================================

    expected_versions = {
        "Logistic Regression": "Tuned V2",
        "Random Forest": "Tuned V2",
        "CatBoost": "Tuned V2",
        "FNN": "Tuned V1"
    }

    for model_name, expected_version in expected_versions.items():

        actual_version = performance.loc[
            performance["Model"] == model_name,
            "Version"
        ].iloc[0]

        assert actual_version == expected_version, (
            f"Incorrect version for {model_name}: "
            f"{actual_version}"
        )

        print(
            f"{model_name}: {actual_version} - Passed!"
        )

    # ======================================
    # 3. VERIFY ALL EIGHT METRICS
    # ======================================

    required_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC (AP)",
        "Brier Score",
        "Log Loss"
    ]

    for metric in required_metrics:

        assert metric in performance.columns, (
            f"Missing metric: {metric}"
        )

        values = performance[
            metric
        ].to_numpy(dtype=float)

        assert np.isfinite(values).all(), (
            f"Invalid values in {metric}"
        )

        assert (
            (values >= 0) & (values <= 1)
        ).all(), (
            f"Metric outside expected range: {metric}"
        )

    print("\nEight Evaluation Metrics: Passed!")

    # ======================================
    # 4. VERIFY RELIABILITY VALUES
    # ======================================

    reliability_reference = pd.read_csv(
        results_folder / "probability_calibration_metrics.csv"
    ).set_index("Model")

    model_labels = {
        "Logistic Regression": "LR V2",
        "Random Forest": "RF V2",
        "CatBoost": "CatBoost V2",
        "FNN": "FNN V1"
    }

    for model_name, calibration_label in model_labels.items():

        selected_row = performance.loc[
            performance["Model"] == model_name
        ].iloc[0]

        reference_row = reliability_reference.loc[
            calibration_label
        ]

        for metric in ["Brier Score", "Log Loss"]:

            assert np.isclose(
                selected_row[metric],
                reference_row[metric],
                atol=1e-10,
                rtol=0
            ), (
                f"{model_name}: {metric} mismatch."
            )

    print("Probability Reliability Matching: Passed!")

    # ======================================
    # 5. TEST SINGLE MODEL FILTERING
    # ======================================

    catboost_performance = get_model_performance(
        model_name="CatBoost"
    )

    assert len(catboost_performance) == 1

    assert (
        catboost_performance["Model"].iloc[0]
        == "CatBoost"
    )

    assert (
        catboost_performance["Version"].iloc[0]
        == "Tuned V2"
    )

    print("Single Model Filtering: Passed!")

    # ======================================
    # 6. TEST INVALID MODEL NAME
    # ======================================

    try:
        get_model_performance(
            model_name="Unknown Model"
        )

    except ValueError:
        print("Invalid Model Name: Correctly Rejected")

    else:
        raise AssertionError(
            "Invalid model name was accepted."
        )

    # ======================================
    # 7. DISPLAY FINAL COMPARISON
    # ======================================

    print("\n==========================================")
    print("FINAL MODEL PERFORMANCE & RELIABILITY")
    print("==========================================")

    print(
        performance.round(4).to_string(
            index=False
        )
    )

    # Identify models with the best metrics
    best_f1 = performance.loc[
        performance["F1-score"].idxmax(),
        "Model"
    ]

    best_roc_auc = performance.loc[
        performance["ROC-AUC"].idxmax(),
        "Model"
    ]

    best_brier = performance.loc[
        performance["Brier Score"].idxmin(),
        "Model"
    ]

    best_log_loss = performance.loc[
        performance["Log Loss"].idxmin(),
        "Model"
    ]

    print("\nModel Comparison Highlights:")
    print("Highest F1-score:", best_f1)
    print("Highest ROC-AUC:", best_roc_auc)
    print("Lowest Brier Score:", best_brier)
    print("Lowest Log Loss:", best_log_loss)

    print("\nAll Model Performance Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")








# ==========================================
# RUN ALL SIX FUNCTION TESTS
# ==========================================

if __name__ == "__main__":

    # Function 1
    test_cancellation_prediction()

    # Function 2
    test_risk_level_classification()

    # Function 3
    test_shap_local_explanation()

    # Function 4
    test_revenue_at_risk()

    # Function 5
    test_booking_priority_ranking()

    # Function 6
    test_model_performance()
