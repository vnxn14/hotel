BOOKING_FEATURES = ['lead_time','arrival_season','arrival_month_sin','arrival_month_cos','hotel',
 'stays_in_weekend_nights','stays_in_week_nights','adults','children','babies','total_guests',
 'market_segment','reserved_room_type','adr','booking_changes','total_of_special_requests']
GUEST_FEATURES = ['is_repeated_guest','previous_bookings_not_canceled','previous_cancellations',
 'historical_cancellation_rate','customer_type','country','adr','meal','reserved_room_type',
 'total_of_special_requests','stays_in_week_nights','adults','children','babies','total_guests','total_stay_nights']

def available_features(df, kind):
    features = BOOKING_FEATURES if kind=='booking' else GUEST_FEATURES
    return [c for c in features if c in df.columns]
