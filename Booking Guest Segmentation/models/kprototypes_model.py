"""K-Prototypes helpers with a lazy optional dependency."""
import numpy as np


def build_model(n_clusters=4, gamma=None, random_state=42):
    try:
        from kmodes.kprototypes import KPrototypes
    except ImportError as exc:
        raise ImportError("K-Prototypes requires the optional 'kmodes' dependency. Install it with: pip install kmodes") from exc
    return KPrototypes(n_clusters=n_clusters, init='Cao', n_init=5, verbose=0, gamma=gamma, random_state=random_state)


def make_mixed_array(df, features, numerical, categorical, fit_indices=None):
    X = df[features].copy()
    for c in numerical:
        values = __import__('pandas').to_numeric(X[c], errors='coerce')
        median = values.median()
        X[c] = values.fillna(0 if __import__('pandas').isna(median) else median).astype(float)
    for c in categorical:
        X[c] = X[c].where(X[c].notna(), 'Unknown').astype(str)
    return X.to_numpy(dtype=object), [features.index(c) for c in categorical]
