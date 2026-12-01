
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import shap
from catboost import Pool
from pathlib import Path
from functools import lru_cache
from scipy.special import expit
from sklearn.preprocessing import OrdinalEncoder


# ==========================================
# STEP 20.1: MODEL CONFIGURATION AND LOADING
# ==========================================

project_root = Path(__file__).resolve().parent.parent
models_folder = (project_root / "cancellation_prediction" / "saved_models")
results_folder = (project_root / "cancellation_prediction" / "results")

THRESHOLD = 0.50


# Final selected model versions
MODEL_FILES = {
    "Logistic Regression": "lr_tuned_v1.joblib",
    "Random Forest": "rf_tuned_v2.joblib",
    "CatBoost": "catboost_tuned_v2.joblib",
    "FNN": "ann_selected_v2.keras"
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

    model_path = (models_folder / MODEL_FILES[model_name])

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")


    # ======================================
    # LOGISTIC REGRESSION AND RANDOM FOREST
    # ======================================

    if model_name in ["Logistic Regression","Random Forest"]: 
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
                raise KeyError(f"Missing CatBoost package key: {key}")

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

        preprocessor_path = (models_folder / "ann_preprocessor_v2.joblib")
        
        if not preprocessor_path.exists():
            raise FileNotFoundError(f"FNN preprocessor not found: {preprocessor_path}")

        model = tf.keras.models.load_model(model_path,compile=False)
        preprocessor = joblib.load(preprocessor_path)
        
        return {
            "model_name": model_name,
            "model_type": "fnn",
            "model": model,
            "preprocessor": preprocessor
        }




# CANCELLATION RISK PREDICTION

def predict_cancellation(booking_data,model_name="CatBoost"):

    # PREPARE BOOKING INPUT
    if isinstance(booking_data, dict) : X = pd.DataFrame([booking_data])
    elif isinstance(booking_data, list) : X = pd.DataFrame(booking_data)
    elif isinstance(booking_data, pd.DataFrame) : X = booking_data.copy()
    else:
        raise TypeError("booking_data must be a dict, list of dicts, or pandas DataFrame.")

    if X.empty:
        raise ValueError("Booking data cannot be empty.")



    # LOAD SELECTED MODEL
    loaded = load_selected_model(model_name)
    model = loaded["model"]
    model_type = loaded["model_type"]
    preprocessor = loaded["preprocessor"]



    # IDENTIFY REQUIRED FEATURES
    if model_type == "catboost":
        required_features = list(preprocessor["feature_columns"])

    elif model_type == "fnn":
        required_features = list(preprocessor.feature_names_in_)

    else:
        required_features = list(model.feature_names_in_)


    missing_features = [
        col for col in required_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError("Missing booking features: " + ", ".join(missing_features))
    
    
    # Preserve training feature order
    X = X.loc[:, required_features].copy()



    # APPLY MODEL PREPROCESSING
    if model_type == "catboost":

        categorical_features = set(preprocessor["categorical_features"])
        numeric_medians = (preprocessor["numeric_medians"])

        for col in required_features:
            if col in categorical_features:
                X[col] = X[col].fillna("Unknown").astype(str)
                
            else:
                X[col] = pd.to_numeric(X[col],errors="coerce")

                if X[col].isna().any():
                    
                    if col not in numeric_medians:
                        raise ValueError(f"Missing numeric median: {col}")

                    X[col] = X[col].fillna(numeric_medians[col])

        probabilities = model.predict_proba(X)[:, 1]

    elif model_type == "fnn":
        X_processed = preprocessor.transform(X).astype("float32")
        probabilities = model.predict(X_processed,verbose=0).ravel()

    else:
        probabilities = model.predict_proba(X)[:, 1]



    # VALIDATE PREDICTIONS
    probabilities = np.asarray(probabilities,dtype=float).ravel()

    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned invalid probabilities.")

    if np.any((probabilities < 0) |(probabilities > 1)):
        raise ValueError("Predicted probabilities must be between 0 and 1.")



    # PREDICT CANCELLATION STATUS
    predictions = (probabilities >= THRESHOLD).astype(int)


    # RETURN PREDICTION RESULTS
    results = pd.DataFrame({
        "Model": model_name,
        "Cancellation Probability": probabilities,
        "Cancellation Probability (%)": (probabilities * 100).round(2),
        "Predicted Cancellation": predictions,
        "Prediction Status": np.where(predictions == 1,"Likely to Cancel","Unlikely to Cancel")
    })

    return results




# RISK LEVEL CLASSIFICATION

def classify_risk_level(cancellation_probability,low_threshold=0.30,high_threshold=0.70):

    # Validate thresholds
    if not (0 < low_threshold < high_threshold < 1):
        raise ValueError("Thresholds must satisfy 0 < low_threshold < high_threshold < 1.")

    # Validate probability
    probability = float(cancellation_probability)
    if not np.isfinite(probability):
        raise ValueError("Cancellation probability must be finite.")

    if not 0 <= probability <= 1:
        raise ValueError("Cancellation probability must be between 0 and 1.")

    # Classify risk level
    if probability < low_threshold:
        return "Low Risk"

    elif probability < high_threshold:
        return "Medium Risk"

    else:
        return "High Risk"




# TEST RISK LEVEL CLASSIFICATION

def test_risk_level_classification():
    print("\nSTEP 21.2: Test Risk Level Classification")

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
        actual = classify_risk_level(probability)

        assert actual == expected, (
            f"Failed for probability {probability}: "
            f"Expected {expected}, got {actual}"
        )

        test_results.append({
            "Probability (%)": round(probability * 100, 2),
            "Expected Risk": expected,
            "Actual Risk": actual,
            "Result": "Passed"
        })

    print("\nRisk Level Boundary Tests:" + pd.DataFrame(test_results).to_string(index=False))



    # TEST INVALID PROBABILITIES
    invalid_probabilities = [-0.10, 1.10, np.nan, np.inf]

    for probability in invalid_probabilities:

        try:
            classify_risk_level(probability)

        except ValueError:
            print(
                f"Invalid Probability {probability}: "
                "Correctly Rejected"
            )

        else:
            raise AssertionError(f"Invalid probability was accepted: {probability}")



    # TEST WITH REAL BOOKING PREDICTION
    validation_path = (project_root / "processed_data" / "cp_validation.csv")
    validation_df = pd.read_csv(validation_path)
    booking = validation_df.drop(columns=["is_canceled"]).iloc[[0]]
    prediction = predict_cancellation(booking_data=booking,model_name="CatBoost")
    prediction["Risk Level"] = (prediction["Cancellation Probability"].apply(classify_risk_level))

    print("\nReal Booking Prediction + Risk Level:")
    print(prediction.to_string(index=False))
    print("\nAll Risk Level Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")




# ==========================================
# LOGISTIC REGRESSION SHAP EXPLANATION
# ==========================================

@lru_cache(maxsize=1)
def load_logistic_shap():

    loaded = load_selected_model("Logistic Regression")
    pipeline = loaded["model"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    required_features = list(pipeline.feature_names_in_)

    # Use training data as SHAP background
    train_path = project_root / "processed_data" / "cp_train.csv"

    train_df = pd.read_csv(
        train_path,
        usecols=required_features
    )

    background = train_df.sample(
        n=min(100, len(train_df)),
        random_state=42
    )

    background = background.loc[:, required_features]

    # Apply saved preprocessing
    background_processed = np.asarray(
        preprocessor.transform(background),
        dtype=float
    )

    # Create SHAP LinearExplainer
    explainer = shap.LinearExplainer(
        classifier,
        background_processed
    )

    # Map encoded columns to original features
    original_features = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            original_features.extend(list(columns))

        elif name == "cat":
            encoder = transformer.named_steps["encoder"]

            for feature, categories in zip(
                columns, encoder.categories_
            ):
                original_features.extend(
                    [feature] * len(categories)
                )

    if len(original_features) != background_processed.shape[1]:
        raise ValueError("SHAP feature mapping mismatch.")

    return pipeline, preprocessor, explainer, required_features, original_features


def explain_logistic_regression(X, top_n=10):

    (
        pipeline,
        preprocessor,
        explainer,
        required_features,
        original_features
    ) = load_logistic_shap()

    # Prepare one booking
    X = X.loc[:, required_features].copy()

    X_processed = np.asarray(
        preprocessor.transform(X),
        dtype=float
    )

    # Calculate SHAP values
    shap_values = np.asarray(
        explainer.shap_values(X_processed),
        dtype=float
    ).reshape(-1)

    expected_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    # Combine One-Hot Encoded SHAP values
    grouped_shap = {
        feature: 0.0
        for feature in required_features
    }

    for feature, value in zip(original_features, shap_values):
        grouped_shap[feature] += float(value)

    # Get actual prediction
    probability = float(
        pipeline.predict_proba(X)[0, 1]
    )

    # Verify SHAP reconstruction
    reconstructed_probability = float(
        expit(expected_value + shap_values.sum())
    )

    if not np.isclose(
        probability,
        reconstructed_probability,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Logistic Regression SHAP reconstruction failed.")

    # Create explanation table
    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][feature])
            for feature in required_features
        ],
        "SHAP Value": [
            grouped_shap[feature]
            for feature in required_features
        ]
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

    explanation_df = (
        explanation_df
        .sort_values("Absolute Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return {
        "Model": "Logistic Regression",
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }
    
    
    
# ==========================================
# RANDOM FOREST SHAP EXPLANATION
# ==========================================

@lru_cache(maxsize=1)
def load_random_forest_shap():

    loaded = load_selected_model("Random Forest")
    pipeline = loaded["model"]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    required_features = list(pipeline.feature_names_in_)

    # Create Tree SHAP Explainer
    explainer = shap.TreeExplainer(
        classifier,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )

    # Map encoded features to original features
    original_features = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            original_features.extend(list(columns))

        elif name == "cat":
            encoder = transformer.named_steps["encoder"]

            for feature, categories in zip(
                columns,
                encoder.categories_
            ):
                original_features.extend(
                    [feature] * len(categories)
                )

    return (
        pipeline,
        preprocessor,
        explainer,
        required_features,
        original_features
    )


def explain_random_forest(X, top_n=10):

    (
        pipeline,
        preprocessor,
        explainer,
        required_features,
        original_features
    ) = load_random_forest_shap()

    # Prepare one booking
    X = X.loc[:, required_features].copy()

    X_processed = preprocessor.transform(X)

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    X_processed = np.asarray(X_processed, dtype=float)

    # Validate feature mapping
    if len(original_features) != X_processed.shape[1]:
        raise ValueError("Random Forest SHAP feature mapping mismatch.")

    # Calculate Tree SHAP values
    shap_values = np.asarray(
        explainer.shap_values(X_processed),
        dtype=float
    )

    # Select Class 1: Cancellation
    classifier = pipeline.named_steps["classifier"]
    class_index = list(classifier.classes_).index(1)

    if shap_values.ndim != 3:
        raise ValueError("Unexpected Random Forest SHAP output shape.")

    feature_shap_values = shap_values[0, :, class_index]

    expected_value = float(
        np.asarray(explainer.expected_value)[class_index]
    )

    # Combine One-Hot Encoded SHAP values
    grouped_shap = {
        feature: 0.0
        for feature in required_features
    }

    for feature, value in zip(
        original_features,
        feature_shap_values
    ):
        grouped_shap[feature] += float(value)

    # Get actual cancellation probability
    probability = float(
        pipeline.predict_proba(X)[0, class_index]
    )

    # Verify SHAP reconstruction
    reconstructed_probability = float(
        expected_value + feature_shap_values.sum()
    )

    if not np.isclose(
        probability,
        reconstructed_probability,
        atol=1e-5,
        rtol=0
    ):
        raise ValueError(
            "Random Forest SHAP reconstruction failed."
        )

    # Create explanation table
    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][feature])
            for feature in required_features
        ],
        "SHAP Value": [
            grouped_shap[feature]
            for feature in required_features
        ]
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

    explanation_df = (
        explanation_df
        .sort_values("Absolute Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return {
        "Model": "Random Forest",
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }
    
    
# ==========================================
# FNN SHAP EXPLANATION
# ==========================================

@lru_cache(maxsize=1)
def load_fnn_shap():

    loaded = load_selected_model("FNN")
    preprocessor = loaded["preprocessor"]
    required_features = list(preprocessor.feature_names_in_)

    # Load training data for SHAP background
    train_path = project_root / "processed_data" / "cp_train.csv"

    train_df = pd.read_csv(
        train_path,
        usecols=required_features
    )

    if train_df.empty:
        raise ValueError("FNN SHAP background data is empty.")

    train_df = train_df.loc[:, required_features]

    categorical_features = train_df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_features = [
        feature for feature in required_features
        if feature not in categorical_features
    ]

    # Temporary encoding for Kernel SHAP
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    if categorical_features:
        encoder.fit(
            train_df[categorical_features]
            .fillna("Unknown")
            .astype(str)
        )

    numeric_medians = {
        feature: pd.to_numeric(
            train_df[feature],
            errors="coerce"
        ).median()
        for feature in numeric_features
    }

    def encode_features(X):

        encoded = X.loc[:, required_features].copy()

        for feature in numeric_features:
            encoded[feature] = (
                pd.to_numeric(encoded[feature], errors="coerce")
                .fillna(numeric_medians[feature])
                .fillna(0.0)
            )

        if categorical_features:
            encoded[categorical_features] = encoder.transform(
                encoded[categorical_features]
                .fillna("Unknown")
                .astype(str)
            )

        return encoded.to_numpy(dtype=float)

    # Decode categorical features before FNN prediction
    def predict_fnn_probability(encoded_values):

        values = np.asarray(
            encoded_values,
            dtype=float
        ).reshape(-1, len(required_features))

        X = pd.DataFrame(
            values,
            columns=required_features
        )

        if categorical_features:
            category_codes = np.rint(
                X[categorical_features].to_numpy()
            )

            decoded = encoder.inverse_transform(
                category_codes
            )

            X[categorical_features] = pd.DataFrame(
                decoded,
                columns=categorical_features,
                index=X.index
            )

        return predict_cancellation(
            booking_data=X,
            model_name="FNN"
        )["Cancellation Probability"].to_numpy(dtype=float)

    # Use a small, reproducible background sample
    background = train_df.sample(
        n=min(12, len(train_df)),
        random_state=42
    )

    background_encoded = encode_features(background)

    explainer = shap.KernelExplainer(
        predict_fnn_probability,
        background_encoded,
        link="identity"
    )

    return (
        explainer,
        encode_features,
        predict_fnn_probability,
        required_features
    )


def explain_fnn(X, top_n=10):

    (
        explainer,
        encode_features,
        predict_fnn_probability,
        required_features
    ) = load_fnn_shap()

    X = X.loc[:, required_features].copy()

    X_encoded = encode_features(X)

    # Verify temporary encoding preserves the prediction
    probability = float(
        predict_cancellation(
            booking_data=X,
            model_name="FNN"
        )["Cancellation Probability"].iloc[0]
    )

    encoded_probability = float(
        predict_fnn_probability(X_encoded)[0]
    )

    if not np.isclose(
        probability,
        encoded_probability,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("FNN SHAP input encoding mismatch.")

    # Calculate SHAP for 29 original features
    shap_values = np.asarray(
        explainer.shap_values(
            X_encoded,
            nsamples=256,
            l1_reg="num_features(29)",
            silent=True
        ),
        dtype=float
    ).reshape(-1)

    if len(shap_values) != len(required_features):
        raise ValueError("FNN SHAP feature count mismatch.")

    expected_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    # SHAP values are in probability units
    reconstructed_probability = float(
        expected_value + shap_values.sum()
    )

    if not np.isclose(
        probability,
        reconstructed_probability,
        atol=1e-4,
        rtol=0
    ):
        raise ValueError("FNN SHAP reconstruction failed.")

    # Generate explanation table
    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][feature])
            for feature in required_features
        ],
        "SHAP Value": shap_values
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

    explanation_df = (
        explanation_df
        .sort_values("Absolute Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return {
        "Model": "FNN",
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }





# ==========================================
# FNN SHAP EXPLANATION
# ==========================================

@lru_cache(maxsize=1)
def load_fnn_shap():

    loaded = load_selected_model("FNN")
    preprocessor = loaded["preprocessor"]
    required_features = list(preprocessor.feature_names_in_)

    # Load training data for SHAP background
    train_path = project_root / "processed_data" / "cp_train.csv"

    train_df = pd.read_csv(
        train_path,
        usecols=required_features
    )

    if train_df.empty:
        raise ValueError("FNN SHAP background data is empty.")

    train_df = train_df.loc[:, required_features]

    categorical_features = train_df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_features = [
        feature for feature in required_features
        if feature not in categorical_features
    ]

    # Temporary encoding for Kernel SHAP
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    if categorical_features:
        encoder.fit(
            train_df[categorical_features]
            .fillna("Unknown")
            .astype(str)
        )

    numeric_medians = {
        feature: pd.to_numeric(
            train_df[feature],
            errors="coerce"
        ).median()
        for feature in numeric_features
    }

    def encode_features(X):

        encoded = X.loc[:, required_features].copy()

        for feature in numeric_features:
            encoded[feature] = (
                pd.to_numeric(encoded[feature], errors="coerce")
                .fillna(numeric_medians[feature])
                .fillna(0.0)
            )

        if categorical_features:
            encoded[categorical_features] = encoder.transform(
                encoded[categorical_features]
                .fillna("Unknown")
                .astype(str)
            )

        return encoded.to_numpy(dtype=float)

    # Decode categorical features before FNN prediction
    def predict_fnn_probability(encoded_values):

        values = np.asarray(
            encoded_values,
            dtype=float
        ).reshape(-1, len(required_features))

        X = pd.DataFrame(
            values,
            columns=required_features
        )

        if categorical_features:
            category_codes = np.rint(
                X[categorical_features].to_numpy()
            )

            decoded = encoder.inverse_transform(
                category_codes
            )

            X[categorical_features] = pd.DataFrame(
                decoded,
                columns=categorical_features,
                index=X.index
            )

        return predict_cancellation(
            booking_data=X,
            model_name="FNN"
        )["Cancellation Probability"].to_numpy(dtype=float)

    # Use a small, reproducible background sample
    background = train_df.sample(
        n=min(12, len(train_df)),
        random_state=42
    )

    background_encoded = encode_features(background)

    explainer = shap.KernelExplainer(
        predict_fnn_probability,
        background_encoded,
        link="identity"
    )

    return (
        explainer,
        encode_features,
        predict_fnn_probability,
        required_features
    )


def explain_fnn(X, top_n=10):

    (
        explainer,
        encode_features,
        predict_fnn_probability,
        required_features
    ) = load_fnn_shap()

    X = X.loc[:, required_features].copy()

    X_encoded = encode_features(X)

    # Verify temporary encoding preserves the prediction
    probability = float(
        predict_cancellation(
            booking_data=X,
            model_name="FNN"
        )["Cancellation Probability"].iloc[0]
    )

    encoded_probability = float(
        predict_fnn_probability(X_encoded)[0]
    )

    if not np.isclose(
        probability,
        encoded_probability,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("FNN SHAP input encoding mismatch.")

    # Calculate SHAP for 29 original features
    shap_values = np.asarray(
        explainer.shap_values(
            X_encoded,
            nsamples=256,
            l1_reg="num_features(29)",
            silent=True
        ),
        dtype=float
    ).reshape(-1)

    if len(shap_values) != len(required_features):
        raise ValueError("FNN SHAP feature count mismatch.")

    expected_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    # SHAP values are in probability units
    reconstructed_probability = float(
        expected_value + shap_values.sum()
    )

    if not np.isclose(
        probability,
        reconstructed_probability,
        atol=1e-4,
        rtol=0
    ):
        raise ValueError("FNN SHAP reconstruction failed.")

    # Generate explanation table
    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][feature])
            for feature in required_features
        ],
        "SHAP Value": shap_values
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

    explanation_df = (
        explanation_df
        .sort_values("Absolute Impact", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return {
        "Model": "FNN",
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }




# SHAP LOCAL EXPLANATION

def explain_prediction(booking_data, model_name, top_n=10):

    # PREPARE BOOKING INPUT
    if isinstance(booking_data, dict):
        X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, pd.DataFrame):
        X = booking_data.copy()

    else:
        raise TypeError("Invalid booking data type.")

    # LOGISTIC REGRESSION SHAP
    if model_name == "Logistic Regression":
        return explain_logistic_regression(X, top_n=top_n)

    # RANDOM FOREST SHAP
    if model_name == "Random Forest":
        return explain_random_forest(X, top_n=top_n)

    # FNN SHAP
    if model_name == "FNN":
        return explain_fnn(X, top_n=top_n)

    # CATBOOST SHAP
    if model_name != "CatBoost":
        raise ValueError(f"Unknown model: {model_name}")


    # LOAD SELECTED CATBOOST MODEL
    loaded = load_selected_model(model_name)
    model = loaded["model"]
    package = loaded["preprocessor"]
    required_features = list(package["feature_columns"])
    categorical_features = list(package["categorical_features"])
    numeric_medians = package["numeric_medians"]
    
    missing_features = [
        col for col in required_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError("Missing booking features: " + ", ".join(missing_features))

    X = X.loc[:, required_features].copy()



    # APPLY SAVED PREPROCESSING
    for col in required_features:

        if col in categorical_features:
            X[col] = (X[col].fillna("Unknown").astype(str))

        else:
            X[col] = pd.to_numeric(X[col],errors="coerce")

            if X[col].isna().any():

                if col not in numeric_medians:
                    raise ValueError(f"Missing numeric median: {col}")

                X[col] = X[col].fillna(numeric_medians[col])



    # CALCULATE SHAP VALUES
    pool = Pool(data=X,cat_features=categorical_features)
    shap_values = np.asarray(model.get_feature_importance(data=pool,type="ShapValues")
)

    # Last column contains the expected value
    feature_shap_values = shap_values[0, :-1]
    expected_value = float(shap_values[0, -1])

    # Get actual predicted probability
    probability = float(model.predict_proba(pool)[0, 1])



    # IDENTIFY IMPORTANT FEATURES
    explanation_df = pd.DataFrame({
        "Feature": required_features,
        "Feature Value": [
            str(X.iloc[0][col])
            for col in required_features
        ],
        "SHAP Value": feature_shap_values
    })

    explanation_df["Absolute Impact"] = (explanation_df["SHAP Value"].abs())
    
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
    explanation_df = (explanation_df.sort_values(by="Absolute Impact",ascending=False).head(top_n).reset_index(drop=True))


    # RETURN SHAP EXPLANATION
    return {
        "Model": model_name,
        "Cancellation Probability": probability,
        "Expected Value": expected_value,
        "SHAP Explanation": explanation_df
    }




# TEST SHAP LOCAL EXPLANATION

def test_shap_local_explanation():

    print("\nSTEP 22.2: Test SHAP Local Explanation")



    # LOAD REAL VALIDATION BOOKING
    validation_path = (project_root / "processed_data" / "cp_validation.csv")
    validation_df = pd.read_csv(validation_path)
    booking = validation_df.drop(columns=["is_canceled"]).iloc[[0]].copy()
    actual_status = int(validation_df["is_canceled"].iloc[0])

    print("\nBooking Information:")
    print("Number of Features:", booking.shape[1])
    print("Actual Cancellation:", actual_status)



    # GET CATBOOST PREDICTION
    prediction = predict_cancellation(booking_data=booking,model_name="CatBoost")
    predicted_probability = float(prediction["Cancellation Probability"].iloc[0])

    print(f"\nCancellation Probability: {predicted_probability * 100:.2f}%")



    # CALCULATE ALL 29 SHAP VALUES
    explanation = explain_prediction(booking_data=booking, model_name="CatBoost", top_n=29)
    shap_df = explanation["SHAP Explanation"]

    assert len(shap_df) == 29, ("Expected SHAP values for 29 features.")
    assert shap_df["Feature"].is_unique, ("Duplicate features found.")
    assert np.isfinite(shap_df["SHAP Value"].to_numpy()).all(), "Invalid SHAP values."

    print("\nSHAP Features:", len(shap_df))



    # CHECK SHAP PREDICTION CONSISTENCY
    shap_probability = float(explanation["Cancellation Probability"])
    assert np.isclose(predicted_probability, shap_probability, atol=1e-6, rtol=0), "Prediction and SHAP probabilities do not match."

    # CatBoost SHAP values are in raw-score units
    expected_value = float(explanation["Expected Value"])
    total_shap_value = float(shap_df["SHAP Value"].sum())
    reconstructed_raw_score = (expected_value + total_shap_value)

    # Convert raw score to probability
    reconstructed_probability = float(expit(reconstructed_raw_score))
    assert np.isclose(reconstructed_probability, predicted_probability, atol=1e-6, rtol=0), "SHAP reconstruction does not match prediction."

    print("\nSHAP Reconstruction Check:")
    print("Expected Value:", round(expected_value, 6))
    print("Sum of SHAP Values:", round(total_shap_value, 6))
    print("Raw Score:", round(reconstructed_raw_score, 6))
    print("Reconstructed Probability:", round(reconstructed_probability, 6))
    print("Original Probability:",round(predicted_probability, 6))
    print("SHAP Reconstruction: Passed!")



    # CHECK IMPACT DIRECTIONS
    for _, row in shap_df.iterrows():

        shap_value = float(row["SHAP Value"])
        direction = row["Impact Direction"]

        if shap_value > 0:
            expected_direction = ("Increases Cancellation Risk")

        elif shap_value < 0:
            expected_direction = ("Decreases Cancellation Risk")

        else:
            expected_direction = "No Impact"

        assert direction == expected_direction, (f"Incorrect SHAP direction: {row['Feature']}")

    print("\nSHAP Impact Directions: Passed!")



    # DISPLAY TOP 10 IMPORTANT FEATURES
    print("\nTop 10 Features Affecting This Booking:")

    display_columns = ["Feature", "Feature Value", "SHAP Value", "Impact Direction"]

    print(shap_df[display_columns].head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    
    
    # TEST RISK LEVEL INTEGRATION
    risk_level = classify_risk_level(predicted_probability)

    print("\nFinal Booking Explanation:")
    print("Model: CatBoost")
    print(f"Cancellation Probability: {predicted_probability * 100:.2f}%")
    print("Risk Level:", risk_level)
    print("\nAll SHAP Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")




# REVENUE AT RISK ESTIMATION

def calculate_revenue_at_risk(booking_data, model_name="CatBoost"):


    # PREPARE BOOKING DATA

    if isinstance(booking_data, dict): X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, list): X = pd.DataFrame(booking_data)

    elif isinstance(booking_data, pd.DataFrame): X = booking_data.copy()

    else:
        raise TypeError("booking_data must be a dictionary, list of dictionaries, or DataFrame.")

    if X.empty:
        raise ValueError("Booking data cannot be empty.")


    
    # CHECK REVENUE FEATURES
    revenue_features = ["adr", "stays_in_weekend_nights", "stays_in_week_nights"]

    missing_features = [
        col for col in revenue_features
        if col not in X.columns
    ]

    if missing_features:
        raise ValueError("Missing booking features: " + ", ".join(missing_features))


    # Convert revenue features to numeric values
    for col in revenue_features:

        X[col] = pd.to_numeric(X[col], errors="coerce")

        values = X[col].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid numeric values in {col}.")

        if (values < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")


    
    # CALCULATE BOOKING REVENUE
    total_nights = (X["stays_in_weekend_nights"] + X["stays_in_week_nights"]).to_numpy(dtype=float)
    adr = X["adr"].to_numpy(dtype=float)
    booking_revenue = adr * total_nights


    # GET CANCELLATION PREDICTION
    prediction = predict_cancellation(booking_data=X, model_name=model_name)
    probabilities = prediction["Cancellation Probability"].to_numpy(dtype=float)


    # CALCULATE EXPECTED REVENUE AT RISK
    revenue_at_risk = (booking_revenue * probabilities)


    # RETURN RESULTS
    results = prediction.copy()
    results["ADR"] = adr
    results["Total Nights"] = total_nights
    results["Estimated Booking Revenue"] = (booking_revenue.round(2))
    results["Expected Revenue at Risk"] = (revenue_at_risk.round(2))
    results["Risk Level"] = (results["Cancellation Probability"].apply(classify_risk_level))

    return results





# TEST REVENUE AT RISK ESTIMATION

def test_revenue_at_risk():

    print("\nSTEP 23.2: Test Revenue at Risk")


    # LOAD VALIDATION BOOKINGS
    validation_path = (project_root / "processed_data" / "cp_validation.csv")
    validation_df = pd.read_csv(validation_path)
    X_val = validation_df.drop(columns=["is_canceled"])


    # Select one real booking
    booking = X_val.iloc[[0]].copy()
    booking["adr"] = 150.0


    # TEST SINGLE BOOKING
    result = calculate_revenue_at_risk(booking_data=booking, model_name="CatBoost")
    assert len(result) == 1
    
    print("\nSingle Booking Revenue at Risk:")
    print(result.to_string(index=False))



    # VERIFY REVENUE FORMULA
    adr = float(booking["adr"].iloc[0])
    total_nights = float(booking["stays_in_weekend_nights"].iloc[0] + booking["stays_in_week_nights"].iloc[0])
    probability = float(result["Cancellation Probability"].iloc[0])
    expected_booking_revenue = (adr * total_nights)
    expected_revenue_at_risk = (expected_booking_revenue * probability)
    actual_booking_revenue = float(result["Estimated Booking Revenue"].iloc[0])
    actual_revenue_at_risk = float(result["Expected Revenue at Risk"].iloc[0]
)
    assert np.isclose(actual_booking_revenue, expected_booking_revenue, atol=0.01), "Booking revenue calculation is incorrect."
    assert np.isclose(actual_revenue_at_risk, expected_revenue_at_risk, atol=0.01), "Revenue at Risk calculation is incorrect."

    print("\nRevenue Formula Verification:")
    print("ADR:", round(adr, 2))
    print("Total Nights:", total_nights)
    print("Booking Revenue:", round(expected_booking_revenue, 2))
    print("Cancellation Probability:", round(probability, 4))
    print("Expected Revenue at Risk:", round(expected_revenue_at_risk, 2))
    print("\nRevenue Calculation: Passed!")



    # TEST MULTIPLE BOOKINGS
    multiple_bookings = X_val.iloc[:3].copy()
    multiple_bookings["adr"] = [150.0, 180.0, 200.0]
    multiple_results = calculate_revenue_at_risk(booking_data=multiple_bookings,model_name="CatBoost")

    assert len(multiple_results) == 3

    expected_values = (multiple_results["Estimated Booking Revenue"] * multiple_results["Cancellation Probability"])

    assert np.allclose(multiple_results["Expected Revenue at Risk"], expected_values, atol=0.01), "Multiple booking calculations are incorrect."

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

  
    
    # TEST ZERO-NIGHT BOOKING
    zero_night_booking = booking.copy()
    zero_night_booking["stays_in_weekend_nights"] = 0
    zero_night_booking["stays_in_week_nights"] = 0
    zero_result = calculate_revenue_at_risk(booking_data=zero_night_booking,model_name="CatBoost")

    assert zero_result["Estimated Booking Revenue"].iloc[0] == 0
    assert zero_result["Expected Revenue at Risk"].iloc[0] == 0

    print("\nZero-Night Booking Test: Passed!")


    
    # TEST INVALID REVENUE INPUTS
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
            calculate_revenue_at_risk(booking_data=invalid_booking, model_name="CatBoost")

        except ValueError:
            print(f"Invalid {column}={invalid_value}: Correctly Rejected")

        else:
            raise AssertionError(f"Invalid value accepted: {column}={invalid_value}")

    print("\nAll Revenue at Risk Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")




# BOOKING PRIORITY RANKING

def rank_bookings(booking_data, model_name="CatBoost"):
    
    
    # PREPARE BOOKING DATA
    if isinstance(booking_data, dict): X = pd.DataFrame([booking_data])

    elif isinstance(booking_data, list): X = pd.DataFrame(booking_data)

    elif isinstance(booking_data, pd.DataFrame): X = booking_data.copy()

    else:
        raise TypeError("booking_data must be a dictionary, list of dictionaries, or DataFrame.")

    if X.empty:
        raise ValueError("Booking data cannot be empty.")



    # CALCULATE REVENUE AT RISK
    results = calculate_revenue_at_risk(booking_data=X, model_name=model_name)


    # PRESERVE ORIGINAL BOOKING NUMBERS
    results.insert(0, "Booking Number", np.arange(1, len(results) + 1))

    # Preserve optional business booking ID
    if "booking_id" in X.columns:
        results.insert(1, "Booking ID", X["booking_id"].to_numpy())


    # CALCULATE PRIORITY SCORE
    # Use unrounded values to rank accurately
    results["_priority_score"] = (
        results["ADR"].to_numpy(dtype=float)
        * results["Total Nights"].to_numpy(dtype=float)
        * results["Cancellation Probability"].to_numpy(dtype=float)
    )


    # RANK BOOKINGS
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

  
    # ASSIGN PRIORITY RANK
    results.insert(0, "Priority Rank", np.arange(1, len(results) + 1))
    
    results = results.drop(columns=["_priority_score"])     # Remove temporary calculation column

    return results






# TEST BOOKING PRIORITY RANKING

def test_booking_priority_ranking():

    print("\nSTEP 24.2: Test Booking Priority Ranking")


    # LOAD REAL VALIDATION BOOKINGS
    validation_path = (project_root / "processed_data" / "cp_validation.csv")
    validation_df = pd.read_csv(validation_path)
    bookings = validation_df.drop(columns=["is_canceled"]).iloc[:3].copy()

    # Sample business inputs for testing
    bookings["adr"] = [150.0, 180.0, 200.0]

    # Add example booking identifiers
    bookings["booking_id"] = ["BK-001", "BK-002", "BK-003"]



    # RANK MULTIPLE BOOKINGS
    ranked = rank_bookings(booking_data=bookings, model_name="CatBoost")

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

    print(ranked[display_columns].to_string(index=False))


    # VERIFY PRIORITY RANK
    assert ranked["Priority Rank"].tolist() == [1, 2, 3], "Priority ranks are incorrect."

    # Recalculate unrounded revenue at risk
    priority_scores = (
        ranked["ADR"].to_numpy(dtype=float)
        * ranked["Total Nights"].to_numpy(dtype=float)
        * ranked[
            "Cancellation Probability"
        ].to_numpy(dtype=float)
    )

    # Higher revenue exposure must appear first
    assert np.all(np.diff(priority_scores) <= 1e-10), "Bookings are not ranked correctly."

    print("\nPriority Ranking Order: Passed!")


    # VERIFY BOOKING IDENTIFIERS
    original_ids = set(bookings["booking_id"])
    ranked_ids = set(ranked["Booking ID"])
    assert original_ids == ranked_ids, ("Booking IDs were lost during ranking.")

    for _, row in ranked.iterrows():
        
        original_booking = bookings.loc[bookings["booking_id"] == row["Booking ID"]].iloc[0]

        assert np.isclose(row["ADR"], original_booking["adr"]), "Booking ID and ADR do not match."

    print("Booking ID Preservation: Passed!")



    # VERIFY REVENUE FORMULA
    expected_revenue_at_risk = (ranked["Estimated Booking Revenue"]* ranked["Cancellation Probability"])

    assert np.allclose(ranked["Expected Revenue at Risk"], expected_revenue_at_risk, atol=0.01), "Revenue at Risk values are incorrect."

    print("Revenue Formula Consistency: Passed!")



    # TEST IDENTICAL BOOKING TIES
    same_booking = bookings.iloc[[0]].copy()
    identical_bookings = pd.concat([same_booking] * 3, ignore_index=True)
    identical_bookings["booking_id"] = ["TIE-001", "TIE-002", "TIE-003"]
    tied_results = rank_bookings(booking_data=identical_bookings, model_name="CatBoost")


    # Equal scores and probabilities must preserve the original booking order
    assert tied_results["Booking ID"].tolist() == [ "TIE-001", "TIE-002", "TIE-003"], "Identical booking tie order is incorrect."
    print("Identical Booking Tie Test: Passed!")


    # TEST ZERO REVENUE TIES
    zero_revenue_bookings = bookings.copy()
    zero_revenue_bookings["adr"] = 0.0
    zero_results = rank_bookings(booking_data=zero_revenue_bookings, model_name="CatBoost")

    assert (zero_results["Expected Revenue at Risk"] == 0).all(), "Zero revenue calculation failed."


    # When revenue exposure is equal, higher cancellation probability ranks first
    sorted_probabilities = zero_results["Cancellation Probability"].to_numpy(dtype=float)

    assert np.all(np.diff(sorted_probabilities) <= 1e-10), "Probability tie-breaker is incorrect."
    
    print("Zero Revenue Tie Test: Passed!")

    print("\nAll Booking Priority Ranking Tests Passed!")
    print("No Models Were Retrained.")
    print("Test Dataset Was Not Used.")





# MODEL PERFORMANCE & RELIABILITY


def get_model_performance(model_name=None):

    performance_path = (
        results_folder / "overall_model_comparison.csv"
    )

    if not performance_path.exists():
        raise FileNotFoundError(
            f"Required results file not found: {performance_path}"
        )

    performance_df = pd.read_csv(performance_path)

    required_columns = [
        "Model",
        "Version",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC (AP)",
        "Overall Score"
    ]

    if not set(required_columns).issubset(performance_df.columns):
        raise ValueError("Missing required performance columns.")

    if set(performance_df["Model"]) != set(MODEL_FILES):
        raise ValueError("Selected model comparison is incomplete.")

    if not performance_df["Model"].is_unique:
        raise ValueError("Duplicate model records found.")

    if model_name is not None:
        if model_name not in MODEL_FILES:
            raise ValueError(f"Unknown model: {model_name}")

        performance_df = performance_df[
            performance_df["Model"] == model_name
        ]

    return performance_df[required_columns].reset_index(drop=True)







# TEST MODEL PERFORMANCE & RELIABILITY


def test_model_performance():

    print("\nSTEP 25.2: Test Model Performance")

    # 1. Load selected model performance
    performance = get_model_performance()

    assert len(performance) == 4
    assert performance["Model"].is_unique
    assert set(performance["Model"]) == set(MODEL_FILES)

    print("All Four Models: Passed!")

    # 2. Verify selected versions
    expected_versions = {
    "Logistic Regression": "Tuned V1",
    "Random Forest": "Tuned V2",
    "CatBoost": "Tuned V2",
    "FNN": "Tuned V2"
}

    for model_name, expected_version in expected_versions.items():

        row = performance.loc[
            performance["Model"] == model_name
        ].iloc[0]

        assert row["Version"] == expected_version, (
            f"Incorrect version for {model_name}"
        )

        print(f"{model_name}: {expected_version} - Passed!")

    # 3. Verify six evaluation metrics
    required_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC (AP)"
    ]

    for metric in required_metrics:

        assert metric in performance.columns

        values = performance[metric].to_numpy(dtype=float)

        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()

    print("Six Evaluation Metrics: Passed!")
    
    # Verify equal-weight overall score
    expected_scores = performance[required_metrics].mean(axis=1) * 100

    assert np.allclose(
        performance["Overall Score"].to_numpy(dtype=float),
        expected_scores.to_numpy(dtype=float),
        atol=1e-6
    ), "Overall Score calculation is incorrect."

    print("Equal-Weight Overall Score: Passed!")


    # 4. Test single model filtering
    catboost = get_model_performance(
        model_name="CatBoost"
    )

    assert len(catboost) == 1
    assert catboost["Model"].iloc[0] == "CatBoost"
    assert catboost["Version"].iloc[0] == "Tuned V2"

    print("Single Model Filtering: Passed!")

    # 5. Test invalid model name
    try:
        get_model_performance("Unknown Model")
    except ValueError:
        print("Invalid Model Name: Correctly Rejected")
    else:
        raise AssertionError("Invalid model name was accepted.")

    # 6. Display final comparison
    print("\nFINAL MODEL PERFORMANCE")
    print(performance.round(4).to_string(index=False))

    best_f1 = performance.loc[
        performance["F1-score"].idxmax(), "Model"
    ]

    best_roc_auc = performance.loc[
        performance["ROC-AUC"].idxmax(), "Model"
    ]

    best_pr_auc = performance.loc[
        performance["PR-AUC (AP)"].idxmax(), "Model"
    ]

    print("\nModel Comparison Highlights:")
    print("Highest F1-score:", best_f1)
    print("Highest ROC-AUC:", best_roc_auc)
    print("Highest PR-AUC:", best_pr_auc)
