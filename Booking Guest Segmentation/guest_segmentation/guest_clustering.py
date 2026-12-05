from booking_segmentation.booking_clustering import run_segmentation


def run_guest_models(df, features, n_clusters=4, algorithms=None, params=None, max_fit_rows=10000):
    return run_segmentation(df, features, n_clusters, algorithms, params, max_fit_rows)
