import pandas as pd
import numpy as np


def preprocess_data(df, missing_strategy='Mode/Median', remove_duplicates=True,
                    outlier_strategy='Keep', outlier_columns=None):
    """Return a cleaned copy and a small audit dictionary."""
    data = df.copy()
    audit = {'rows_before': len(data), 'duplicates_found': int(data.duplicated().sum())}
    if remove_duplicates:
        data = data.drop_duplicates().copy()
    # Fix known data types and invalid values.
    for col in ['children', 'adults', 'babies', 'agent', 'company', 'booking_changes',
                'previous_cancellations', 'previous_bookings_not_canceled']:
        if col in data:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    if 'children' in data:
        data['children'] = data['children'].fillna(0)
    if 'country' in data:
        data['country'] = data['country'].fillna('Unknown').astype(str)
    for col in ['agent', 'company']:
        if col in data:
            data[f'has_{col}'] = data[col].notna().astype(int)
            data[col] = data[col].fillna(0)
    numeric = data.select_dtypes(include=np.number).columns.tolist()
    categorical = data.select_dtypes(exclude=np.number).columns.tolist()
    for col in numeric:
        if data[col].isna().any():
            if missing_strategy == 'Remove rows':
                data = data.dropna(subset=[col])
            elif missing_strategy == 'Zero':
                data[col] = data[col].fillna(0)
            else:
                data[col] = data[col].fillna(data[col].median())
    for col in categorical:
        if data[col].isna().any():
            if missing_strategy == 'Remove rows':
                data = data.dropna(subset=[col])
            else:
                mode = data[col].mode(dropna=True)
                data[col] = data[col].fillna(mode.iloc[0] if len(mode) else 'Unknown')
    if outlier_strategy in ['IQR cap', 'Remove rows']:
        cols = outlier_columns or [c for c in ['adr','lead_time','stays_in_week_nights','stays_in_weekend_nights'] if c in data]
        for col in cols:
            if col not in data or not pd.api.types.is_numeric_dtype(data[col]):
                continue
            q1, q3 = data[col].quantile([.25,.75]); iqr=q3-q1
            lo, hi=q1-1.5*iqr, q3+1.5*iqr
            if outlier_strategy == 'IQR cap': data[col]=data[col].clip(lo,hi)
            else: data=data[data[col].between(lo,hi)]
    # ADR below zero is not a valid price observation; retain a flag and set to missing for later imputation.
    if 'adr' in data:
        data['adr_was_negative'] = (data['adr'] < 0).astype(int)
        data.loc[data['adr'] < 0, 'adr'] = np.nan
        data['adr'] = data['adr'].fillna(data['adr'].median())
    audit.update({'rows_after':len(data), 'rows_removed':int(audit['rows_before']-len(data)),
                  'missing_cells_after':int(data.isna().sum().sum())})
    return data.reset_index(drop=True), audit
