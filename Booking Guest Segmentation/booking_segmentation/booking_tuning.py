from models.segmentation_experiment import FIT_LIMIT, tune_configurations


def tune_booking_models(df, features, k_values=range(2, 9), max_fit_rows=FIT_LIMIT):
    return tune_configurations(df, "booking", features, k_values, max_fit_rows)
