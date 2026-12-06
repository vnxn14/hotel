"""Shared relative ranking for clustering model comparisons."""
import numpy as np
import pandas as pd


def rank_models(results, metric_specs=None, tie_decimals=None):
    df = pd.DataFrame(results).copy()
    if df.empty:
        return df
    specs = metric_specs or {
        'silhouette': (False, 0.20),
        'davies_bouldin': (True, 0.20),
        'calinski_harabasz': (False, 0.20),
        'stability_ari': (False, 0.15),
        'smallest_cluster_pct': (False, 0.15),
        'execution_time': (True, 0.10),
    }
    metric_columns = [column for column in specs if column in df]
    numeric = df[metric_columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.where(np.isfinite(numeric))
    if tie_decimals is not None:
        # Round inputs only for ranking. Keep measured values in the returned rows.
        numeric = numeric.round(tie_decimals)
    eligible = numeric.notna().any(axis=1)
    if "error" in df:
        eligible &= df["error"].isna()
    candidates = int(eligible.sum())

    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for column, (ascending, weight) in specs.items():
        if column not in numeric:
            continue
        values = numeric[column].where(eligible)
        if not values.notna().any():
            continue
        percentile = values.rank(ascending=ascending, method="average") / candidates
        score += percentile.fillna(1.0) * weight
        total_weight += weight
    df["rank_score"] = (score / total_weight).where(eligible) if total_weight else np.nan
    return df.sort_values('rank_score', ascending=True, kind='stable')
