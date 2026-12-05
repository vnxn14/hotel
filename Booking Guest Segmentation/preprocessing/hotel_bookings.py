from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_CSV_VALUES = ["NULL", "Undefined", ""]
ADR_MAX = 1000
LEAD_BINS = [-1, 30, 120, np.inf]
LEAD_LABELS = ["Short", "Medium", "Long"]
WEEKEND_ARRIVAL_DAYS = (4, 5)

GUEST_COLUMNS = ["adults", "children", "babies"]
STAY_COLUMNS = ["stays_in_weekend_nights", "stays_in_week_nights"]
ARRIVAL_COLUMNS = {"year": "arrival_date_year", "month": "arrival_month_num", "day": "arrival_date_day_of_month"}
MISSING_DEFAULTS = {
    "country": "Unknown",
    "meal": "SC",
    "market_segment": "Unknown",
    "distribution_channel": "Unknown",
}
MONTH_NUMBERS = {
    month: number
    for number, month in enumerate(
        ("January", "February", "March", "April", "May", "June",
         "July", "August", "September", "October", "November", "December"), 1
    )
}
SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def clean_booking_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply the hotel-main shared rules using the source columns available."""
    data = raw.replace(MISSING_CSV_VALUES, np.nan)
    for column in (*GUEST_COLUMNS, *STAY_COLUMNS, "adr", "lead_time"):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    if "children" in data:
        data["children"] = data["children"].fillna(0).astype(int)
    for column, default in MISSING_DEFAULTS.items():
        if column in data:
            data[column] = data[column].fillna(default)

    filters = {}
    if all(column in data for column in GUEST_COLUMNS):
        data["total_guests"] = data[GUEST_COLUMNS].sum(axis=1, skipna=False)
        filters["nonpositive guest count"] = data["total_guests"].le(0)
    if all(column in data for column in STAY_COLUMNS):
        data["total_stay_nights"] = data[STAY_COLUMNS].sum(axis=1, skipna=False)
        filters["nonpositive stay length"] = data["total_stay_nights"].le(0)
    if "adr" in data:
        filters["ADR below 0 or at least 1,000"] = data["adr"].lt(0) | data["adr"].ge(ADR_MAX)

    invalid = pd.Series(False, index=data.index)
    details = []
    for reason, matches in filters.items():
        invalid |= matches.fillna(False)
        details.append(f"{reason}: {matches.sum():,}")

    actions = []
    if details:
        actions.append(f"Removed {invalid.sum():,} invalid booking rows ({', '.join(details)}).")
    data = data.loc[~invalid].copy()

    if "arrival_date_month" in data:
        data["arrival_month_num"] = data["arrival_date_month"].map(MONTH_NUMBERS)
        data["arrival_season"] = data["arrival_month_num"].map(SEASONS).fillna("Unknown")
    if all(column in data for column in ARRIVAL_COLUMNS.values()):
        date_parts = {
            part: pd.to_numeric(data[column], errors="coerce")
            for part, column in ARRIVAL_COLUMNS.items()
        }
        data["arrival_date"] = pd.to_datetime(date_parts, errors="coerce")
        valid_date = data["arrival_date"].notna()
        actions.append(f"Removed {(~valid_date).sum():,} rows with invalid arrival dates.")
        data = data.loc[valid_date].copy()
        data["is_weekend_arrival"] = data["arrival_date"].dt.dayofweek.isin(WEEKEND_ARRIVAL_DAYS).astype(int)

    if {"adr", "total_stay_nights"}.issubset(data.columns):
        data["booking_value"] = data["adr"] * data["total_stay_nights"]
    if "lead_time" in data:
        lead_category = pd.cut(data["lead_time"], bins=LEAD_BINS, labels=LEAD_LABELS)
        data["lead_time_category"] = lead_category.astype(object).fillna("Unknown")

    return data.reset_index(drop=True), actions


def add_booking_window(data: pd.DataFrame) -> pd.DataFrame:
    """Add the categorical last-minute booking indicator when lead time is available."""
    if "lead_time" not in data:
        return data
    lead = pd.to_numeric(data["lead_time"], errors="coerce")
    booking_window = lead.between(0, 7).map({True: "0 to 7 days", False: "More than 7 days"})
    return data.assign(booked_within_week=booking_window.where(lead.ge(0), "Unknown"))


def add_party_composition(data: pd.DataFrame) -> pd.DataFrame:
    """Categorize the mix of adults and children on a booking."""
    if not {"adults", "has_children"}.issubset(data.columns):
        return data

    adults = pd.to_numeric(data["adults"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    with_children = data["has_children"].eq(1).fillna(False).to_numpy(dtype=bool)
    party = np.select(
        [with_children, adults == 1, adults == 2, adults >= 3],
        ["With Children", "Solo Adult", "Two Adults", "Three or More Adults"],
        default="Unknown",
    )
    return data.assign(party_composition=party)


def prepare_segmentation_data(
    raw: pd.DataFrame, *, remove_duplicates: bool
) -> tuple[pd.DataFrame, dict]:
    """Clean hotel bookings and add features used by Booking and Guest Segmentation."""
    data, actions = clean_booking_data(raw)
    duplicate_count = int(data.duplicated().sum())
    if remove_duplicates:
        data = data.drop_duplicates(ignore_index=True)
        actions.append(f"Removed {duplicate_count:,} exact duplicate rows for clustering.")
    else:
        actions.append(f"Kept {duplicate_count:,} exact duplicate rows.")

    guest_columns = [column for column in GUEST_COLUMNS if column in data]
    if guest_columns and "total_guests" not in data:
        data["total_guests"] = data[guest_columns].sum(axis=1, min_count=1)
    child_columns = [column for column in ("children", "babies") if column in data]
    if child_columns:
        data["has_children"] = data[child_columns].sum(axis=1).gt(0).astype(int)
    data = add_party_composition(data)
    if all(column in data for column in STAY_COLUMNS):
        nights = data["total_stay_nights"].replace(0, np.nan)
        for period, column in zip(("weekend", "weekday"), STAY_COLUMNS):
            data[f"{period}_stay_ratio"] = (data[column] / nights).fillna(0)
    if "booking_value" in data:
        data["booking_value_estimate"] = data["booking_value"]
    for column in ("agent", "company"):
        if column in data:
            data[f"has_{column}"] = (data[column].notna() & data[column].ne("Unknown")).astype(int)
    date_fields = ("arrival_date_year", "arrival_date_month", "arrival_date_day_of_month", "arrival_month_num")
    if "arrival_date" in data and any(column not in data for column in date_fields):
        arrival = pd.to_datetime(data["arrival_date"], errors="coerce")
        derived = (arrival.dt.year, arrival.dt.month_name(), arrival.dt.day, arrival.dt.month)
        for column, values in zip(date_fields, derived):
            if column not in data:
                data[column] = values
        if "arrival_season" not in data:
            data["arrival_season"] = data["arrival_month_num"].map(SEASONS).fillna("Unknown")
    if "arrival_month_num" in data:
        month_num = pd.to_numeric(data["arrival_month_num"], errors="coerce")
        data["arrival_month_sin"] = np.sin(2 * np.pi * month_num / 12)
        data["arrival_month_cos"] = np.cos(2 * np.pi * month_num / 12)
    if {"previous_cancellations", "previous_bookings_not_canceled"}.issubset(data.columns):
        cancels = pd.to_numeric(data["previous_cancellations"], errors="coerce").fillna(0)
        successes = pd.to_numeric(data["previous_bookings_not_canceled"], errors="coerce").fillna(0)
        data["historical_cancellation_rate"] = (cancels / (cancels + successes).replace(0, np.nan)).fillna(0)

    data = add_booking_window(data)
    report = {
        "original_rows": len(raw),
        "processed_rows": len(data),
        "remaining_missing": int(data.isna().sum().sum()),
        "remove_duplicates": remove_duplicates,
        "actions": actions,
    }
    return data, report
