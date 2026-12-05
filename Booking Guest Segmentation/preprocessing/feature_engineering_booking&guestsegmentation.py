import numpy as np
import pandas as pd

SEASON_MAP = {12:'Winter',1:'Winter',2:'Winter',3:'Spring',4:'Spring',5:'Spring',
              6:'Summer',7:'Summer',8:'Summer',9:'Autumn',10:'Autumn',11:'Autumn'}

def engineer_features(df):
    data=df.copy()
    required_columns = [
    'adults',
    'children',
    'babies',
    'stays_in_weekend_nights',
    'stays_in_week_nights'
    ]

    missing_columns = [
        c for c in required_columns
        if c not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
    )

    for c in required_columns:
        data[c] = pd.to_numeric(data[c], errors='raise')

    if data[c].isna().any():
        raise ValueError(
            f"Column '{c}' contains missing values."
        )
    data['total_guests']=data[['adults','children','babies']].sum(axis=1)
    data['total_stay_nights']=data['stays_in_weekend_nights']+data['stays_in_week_nights']
    if 'adr' in data:
        data['booking_value_estimate']=data['adr'].clip(lower=0)*data['total_stay_nights']
    denom=data['total_stay_nights'].replace(0,np.nan)
    data['weekend_stay_ratio']=(data['stays_in_weekend_nights']/denom).fillna(0)
    data['weekday_stay_ratio']=(data['stays_in_week_nights']/denom).fillna(0)
    data['has_children']=((data['children']+data['babies'])>0).astype(int)
    if 'arrival_date_month' in data:
        month_order={m:i for i,m in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'],1)}
        month_num=data['arrival_date_month'].map(month_order)
        data['arrival_month_num']=month_num.fillna(0).astype(int)
        data['arrival_season']=data['arrival_month_num'].map(SEASON_MAP).fillna('Unknown')
        data['arrival_month_sin']=np.sin(2*np.pi*data['arrival_month_num']/12)
        data['arrival_month_cos']=np.cos(2*np.pi*data['arrival_month_num']/12)
    if 'lead_time' in data:
        data['lead_time_category']=pd.cut(data['lead_time'],[-1,30,90,np.inf],labels=['Short','Medium','Long']).astype(str)
    for c in ['agent','company']:
        if c in data and f'has_{c}' not in data: data[f'has_{c}']=data[c].notna().astype(int)
    if 'previous_cancellations' in data and 'previous_bookings_not_canceled' in data:
        total=data['previous_cancellations'].fillna(0)+data['previous_bookings_not_canceled'].fillna(0)
        data['historical_cancellation_rate']=(data['previous_cancellations'].fillna(0)/total.replace(0,np.nan)).fillna(0)
    return data
