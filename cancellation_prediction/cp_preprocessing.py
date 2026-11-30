
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# STEP 1: LOAD DATASET
project_root = Path(__file__).resolve().parent.parent
file_path = project_root / "processed_data" / "0_base_clean.csv"
df = pd.read_csv(file_path)

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst 5 Rows:\n{df.head()}")


# DATASET INFORMATION
print("\nDataset Information:")
df.info()

# MISSING VALUES
print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False))

# DUPLICATE RECORDS
print("\nDuplicate Records:")
print(df.duplicated().sum())

# TARGET DISTRIBUTION
print("\nCancellation Counts:")
print(df["is_canceled"].value_counts())

print("\nCancellation Percentage:")
print(df["is_canceled"].value_counts(normalize=True).mul(100).round(2))


# LIST ALL COLUMNS
print("\nAvailable Columns:")
for column in df.columns:
    print(column)


# REMOVE DATA LEAKAGE COLUMNS
leakage_columns = ["reservation_status", "reservation_status_date", "booking_changes", "assigned_room_type", "days_in_waiting_list"]
df_cp = df.drop(columns=leakage_columns).copy()
print(f"\nShape After Leakage Removal: {df_cp.shape}")



# FEATURE ENGINEERING

# 1. Has Children / Babies
df_cp["has_children"] = ((df_cp["children"] + df_cp["babies"]) > 0).astype(int)

# 2. Previous Booking History
total_previous_bookings = (df_cp["previous_cancellations"] + df_cp["previous_bookings_not_canceled"])
df_cp["has_booking_history"] = (total_previous_bookings > 0).astype(int)

# 3. Historical Cancellation Rate
df_cp["historical_cancellation_rate"] = (df_cp["previous_cancellations"] / total_previous_bookings.replace(0, float("nan"))).fillna(0)

# 4. Has Agent
df_cp["has_agent"] = df_cp["agent"].notna().astype(int)

# 5. Has Company
df_cp["has_company"] = df_cp["company"].notna().astype(int)


# Remove Original Agent and Company IDs
df_cp = df_cp.drop(columns=["agent", "company"])


# Correct Weekend and Weekday Nights (Saturday / Sunday)
arrival_dates = pd.to_datetime(df_cp["arrival_date"])
check_in = arrival_dates.to_numpy(dtype="datetime64[D]")
check_out = check_in + df_cp["total_stay_nights"].to_numpy().astype("timedelta64[D]")
df_cp["stays_in_weekend_nights"] = np.busday_count(check_in, check_out, weekmask="0000011")
df_cp["stays_in_week_nights"] = (df_cp["total_stay_nights"] - df_cp["stays_in_weekend_nights"])
df_cp["is_weekend_arrival"] = (arrival_dates.dt.dayofweek.isin([5, 6]).astype(int))



# Recalculate Weekend Stay Ratio using corrected weekend nights
df_cp["weekend_stay_ratio"] = (
    df_cp["stays_in_weekend_nights"]
    / df_cp["total_stay_nights"].replace(0, np.nan)
).fillna(0)



print(f"\nShape After Feature Engineering: {df_cp.shape}")
engineered_features = ["has_children", "has_booking_history", "historical_cancellation_rate", "has_agent", "has_company", "weekend_stay_ratio"]
print(f"\nNew Engineered Features:\n{df_cp[engineered_features].head()}")



# FEATURE AVAILABILITY AUDIT
review_columns = ["adr", "total_of_special_requests", "required_car_parking_spaces", "arrival_date_year", "arrival_date_week_number", "arrival_month_num", "lead_time", "lead_time_category", "booking_value"]
print("\nFeatures Requiring Review:")
for column in review_columns:
    if column in df_cp.columns:
        print(
            f"{column}: "
            f"{df_cp[column].nunique()} unique values, "
            f"{df_cp[column].isnull().sum()} missing"
        )
print("\nCurrent Columns:", df_cp.columns.tolist())


# INITIAL FEATURE SELECTION
selected_features = [

    # Hotel Information
    "hotel",

    # Booking Information
    "lead_time", "deposit_type", "market_segment", "distribution_channel", "customer_type",

    # Arrival Information
    "arrival_month_num", "arrival_date_day_of_month", "arrival_season", "is_weekend_arrival",

    # Stay Information
    "stays_in_weekend_nights", "stays_in_week_nights", "total_stay_nights", "weekend_stay_ratio",

    # Guest Information
    "adults", "children", "babies", "total_guests", "has_children", "country", "meal",

    # Booking History
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled", "has_booking_history", "historical_cancellation_rate",

    # Other Information
    "reserved_room_type", "has_agent", "has_company"
]

X = df_cp[selected_features].copy()     # Input Features
y = df_cp["is_canceled"].copy()     # Target Variable

print("\nSelected Feature Count:" + str(X.shape[1]))
print("\nSelected Dataset Shape:" + str(X.shape))
print("\nSelected Features:" + str(X.columns.tolist()))
print("\nMissing Values After Feature Selection:" + str(X.isnull().sum().sum()))
print("\nTarget Shape:" + str(y.shape))



# TRAIN / VALIDATION / TEST SPLIT


# Preserve original split grouping before weekend corrections
X_original = X.copy()
X_original["stays_in_weekend_nights"] = df["stays_in_weekend_nights"]
X_original["stays_in_week_nights"] = df["stays_in_week_nights"]
X_original["is_weekend_arrival"] = df["is_weekend_arrival"]
X_original["weekend_stay_ratio"] = (df["stays_in_weekend_nights"] / df["total_stay_nights"])
groups = pd.util.hash_pandas_object(X_original, index=False)


# Split 1: Training (approximately 70%) + Temporary (30%)
split_1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(split_1.split(X, y, groups=groups))

X_train = X.iloc[train_idx].copy()
y_train = y.iloc[train_idx].copy()
X_temp = X.iloc[temp_idx].copy()
y_temp = y.iloc[temp_idx].copy()


# Split 2: Divide Temporary Set into Validation and Testing
temp_groups = groups.iloc[temp_idx]
split_2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_idx, test_idx = next(split_2.split(X_temp, y_temp, groups=temp_groups))

X_val = X_temp.iloc[val_idx].copy()
y_val = y_temp.iloc[val_idx].copy()
X_test = X_temp.iloc[test_idx].copy()
y_test = y_temp.iloc[test_idx].copy()


# Keep identical corrected feature groups in the same dataset
corrected_groups = pd.util.hash_pandas_object(X, index=False)

# 0 = Train, 1 = Validation, 2 = Test
initial_split = pd.Series(0, index=X.index)
initial_split.iloc[temp_idx[val_idx]] = 1
initial_split.iloc[temp_idx[test_idx]] = 2

# Assign overlapping groups to the higher-numbered split
final_split = initial_split.groupby(corrected_groups).transform("max")


# Keep original split membership and exclude overlapping records
keep_original_split = initial_split.eq(final_split)

X_train = X.loc[(initial_split == 0) & keep_original_split].copy()
y_train = y.loc[(initial_split == 0) & keep_original_split].copy()

X_val = X.loc[(initial_split == 1) & keep_original_split].copy()
y_val = y.loc[(initial_split == 1) & keep_original_split].copy()

X_test = X.loc[(initial_split == 2) & keep_original_split].copy()
y_test = y.loc[(initial_split == 2) & keep_original_split].copy()

print("Excluded Overlapping Bookings:", (~keep_original_split).sum())





# CHECK SPLITTING RESULTS
print("\nData Splitting Results:")

for name, X_part, y_part in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Testing", X_test, y_test)
]:
    print(
        f"{name}: {len(X_part)} records "
        f"({len(X_part) / len(X) * 100:.2f}%), "
        f"Cancellation Rate: {y_part.mean() * 100:.2f}%"
    )


# Check for identical feature group overlap
train_groups = set(corrected_groups.loc[X_train.index])
val_groups = set(corrected_groups.loc[X_val.index])
test_groups = set(corrected_groups.loc[X_test.index])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print("\nGroup Overlap Check: Passed")



# IDENTIFY FEATURE TYPES
categorical_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
numerical_features = X_train.select_dtypes(include=["number"]).columns.tolist()

print("\nCategorical Features:" + str(categorical_features))
print("\nTotal Categorical Features:" + str(len(categorical_features)))
print("\nNumerical Features:" + str(numerical_features))
print("\nTotal Numerical Features:" + str(len(numerical_features)))
print("\nTotal Features:" + str(len(categorical_features) + len(numerical_features)))



# MODEL-SPECIFIC PREPROCESSING

# Pipeline A: Logistic Regression + ANN
numerical_scaled = Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])
categorical_encoded = Pipeline([
    ("imputer", SimpleImputer(strategy="constant",fill_value="Unknown")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
preprocessor_lr_ann = ColumnTransformer([("num", numerical_scaled, numerical_features),("cat", categorical_encoded, categorical_features)])


# Pipeline B: Random Forest
numerical_unscaled = Pipeline([("imputer", SimpleImputer(strategy="median"))])
preprocessor_rf = ColumnTransformer([("num", numerical_unscaled, numerical_features), ("cat", categorical_encoded, categorical_features)])


# Pipeline C: CatBoost
def prepare_catboost_data(data, numeric_fill_values):
    result = data.copy()

    for col in categorical_features:
        result[col] = result[col].fillna("Unknown").astype(str)

    for col in numerical_features:
        result[col] = result[col].fillna(numeric_fill_values[col])

    return result

print("\nModel-Specific Preprocessors Created:")
print("Pipeline A: Logistic Regression + ANN")
print("Pipeline B: Random Forest")
print("Pipeline C: CatBoost")



# TEST PREPROCESSING PIPELINES

# Logistic Regression + ANN
X_train_scaled = preprocessor_lr_ann.fit_transform(X_train)
X_val_scaled = preprocessor_lr_ann.transform(X_val)

# Random Forest
X_train_rf = preprocessor_rf.fit_transform(X_train)
X_val_rf = preprocessor_rf.transform(X_val)

# CatBoost
numeric_fill_values = X_train[numerical_features].median()
X_train_catboost = prepare_catboost_data(X_train, numeric_fill_values)
X_val_catboost = prepare_catboost_data(X_val, numeric_fill_values)

print("\nPreprocessing Test Results")

print("LR / ANN Training Shape:", X_train_scaled.shape)
print("LR / ANN Validation Shape:", X_val_scaled.shape)

print("Random Forest Training Shape:", X_train_rf.shape)
print("Random Forest Validation Shape:", X_val_rf.shape)

print("CatBoost Training Shape:", X_train_catboost.shape)
print("CatBoost Validation Shape:", X_val_catboost.shape)

print("\nAll Preprocessing Pipelines Tested Successfully!")



# SAVE SPLIT DATASETS
output_folder = project_root / "processed_data"
output_folder.mkdir(parents=True, exist_ok=True)

# Include target column in each dataset
train_data = X_train.copy()
train_data["is_canceled"] = y_train

val_data = X_val.copy()
val_data["is_canceled"] = y_val

test_data = X_test.copy()
test_data["is_canceled"] = y_test

# Save CSV files
train_data.to_csv(output_folder / "cp_train.csv", index=False)
val_data.to_csv(output_folder / "cp_validation.csv", index=False)
test_data.to_csv(output_folder / "cp_test.csv", index=False)

print("\nCancellation Prediction Datasets Saved!")
print("Location:", output_folder)
print("Training:", train_data.shape)
print("Validation:", val_data.shape)
print("Testing:", test_data.shape)
