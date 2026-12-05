"""Shared relative ranking for clustering model comparisons."""
import pandas as pd


def rank_models(results):
    df = pd.DataFrame(results)
    if df.empty:
        return df
    specs = {
        'silhouette': (False, 0.20),
        'davies_bouldin': (True, 0.20),
        'calinski_harabasz': (False, 0.20),
        'stability_ari': (False, 0.15),
        'smallest_cluster_pct': (False, 0.15),
        'execution_time': (True, 0.10),
    }
    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, (ascending, weight) in specs.items():
        if col not in df:
            continue
        values = pd.to_numeric(df[col], errors='coerce')
        if values.notna().sum() == 0:
            continue
        score += values.rank(ascending=ascending, pct=True).fillna(1.0) * weight
        total_weight += weight
    df['rank_score'] = score / total_weight if total_weight else float('nan')
    return df.sort_values('rank_score', ascending=True, kind='stable')
