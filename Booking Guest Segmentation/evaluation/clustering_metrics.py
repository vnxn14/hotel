"""Internal clustering scores evaluated on aligned rows."""
import numpy as np
from sklearn import config_context
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_clustering(X, labels, sample_size=5000, random_state=42):
    """Score the full partition or a reproducible sample that represents every cluster."""
    labels = np.asarray(labels)
    clusters, counts = np.unique(labels, return_counts=True)
    if len(clusters) < 2 or len(clusters) >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}

    sample_rows = None
    if sample_size is not None and len(labels) > sample_size:
        # A valid partition needs at least one more evaluated record than clusters.
        size = min(len(labels), max(sample_size, len(clusters) + 1))
        rng = np.random.default_rng(random_state)
        order = np.argsort(labels, kind="stable")
        cluster_starts = np.r_[0, counts.cumsum()[:-1]]
        representatives = order[cluster_starts + rng.integers(counts)]
        remaining = np.setdiff1d(np.arange(len(labels)), representatives, assume_unique=True)
        extra = rng.choice(remaining, size - len(representatives), replace=False)
        sample_rows = np.sort(np.r_[representatives, extra])

    if hasattr(X, "toarray"):
        matrix = (X if sample_rows is None else X.tocsr()[sample_rows]).toarray()
    else:
        matrix = np.asarray(X)
        if sample_rows is not None:
            matrix = matrix[sample_rows]
    evaluation_labels = labels if sample_rows is None else labels[sample_rows]

    with config_context(working_memory=16):
        silhouette = silhouette_score(matrix, evaluation_labels)
    return {
        "silhouette": float(silhouette),
        "davies_bouldin": float(davies_bouldin_score(matrix, evaluation_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, evaluation_labels)),
    }
