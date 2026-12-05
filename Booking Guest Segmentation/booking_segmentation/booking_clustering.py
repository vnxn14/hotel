"""Shared clustering backend used by Booking and Guest segmentation."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import calinski_harabasz_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin

from models.common import prepare_matrix
from models.kprototypes_model import build_model as build_kprototypes
from evaluation.clustering_metrics import evaluate_clustering
from evaluation.model_comparison import rank_models


def run_booking_models(df, features, n_clusters=4, algorithms=None, params=None, max_fit_rows=10000):
    return run_segmentation(df, features, n_clusters, algorithms, params, max_fit_rows)


def run_segmentation(df, features, n_clusters=4, algorithms=None, params=None, max_fit_rows=10000):
    algorithms = algorithms or ['K-Means', 'GMM', 'Agglomerative Clustering', 'K-Prototypes']
    params = params or {}
    work = df[features].copy().reset_index(drop=True)
    if len(work) < 3:
        raise ValueError('At least three records are required for clustering.')
    rng = np.random.default_rng(42)
    fit_idx = np.arange(len(work)) if len(work) <= max_fit_rows else np.sort(rng.choice(len(work), max_fit_rows, replace=False))
    fit_df = work.iloc[fit_idx]
    matrix, transformer, numerical, categorical = prepare_matrix(fit_df, features)
    full_matrix = transformer.transform(work)
    matrix_dense = matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)
    full_dense = full_matrix.toarray() if hasattr(full_matrix, 'toarray') else np.asarray(full_matrix)
    k = min(max(2, int(n_clusters)), len(fit_idx) - 1)
    outputs, records = {}, []

    for name in algorithms:
        p = params.get(name, {})
        try:
            if name == 'K-Means':
                model = KMeans(n_clusters=k, init=p.get('init', 'k-means++'), n_init=int(p.get('n_init', 10)), random_state=42)
                fit_labels = model.fit_predict(matrix_dense)
                labels = model.predict(full_dense)
            elif name == 'GMM':
                model = GaussianMixture(n_components=k, covariance_type=p.get('covariance_type', 'diag'), random_state=42, reg_covar=1e-4)
                model.fit(np.asarray(matrix_dense, dtype=np.float64))
                fit_labels = model.predict(np.asarray(matrix_dense, dtype=np.float64))
                labels = model.predict(np.asarray(full_dense, dtype=np.float64))
            elif name in ('Agglomerative', 'Agglomerative Clustering'):
                model = AgglomerativeClustering(n_clusters=k, linkage=p.get('linkage', 'ward'))
                fit_labels = model.fit_predict(matrix_dense)
                centers = np.vstack([matrix_dense[fit_labels == c].mean(axis=0) for c in sorted(np.unique(fit_labels))])
                labels = pairwise_distances_argmin(full_dense, centers)
                labels[fit_idx] = fit_labels
            elif name == 'K-Prototypes':
                model = build_kprototypes(k, p.get('gamma'), 42)
                raw = fit_df.copy()
                full_raw = work.copy()
                for col in numerical:
                    vals = pd.to_numeric(raw[col], errors='coerce')
                    med = vals.median()
                    full_vals = pd.to_numeric(full_raw[col], errors='coerce').fillna(0 if pd.isna(med) else med).to_numpy(dtype=float).reshape(-1, 1)
                    scaler = StandardScaler().fit(full_vals[fit_idx])
                    full_raw[col] = scaler.transform(full_vals).ravel()
                for col in categorical:
                    full_raw[col] = full_raw[col].where(full_raw[col].notna(), 'Unknown').astype(str)
                obj = full_raw.to_numpy(dtype=object)
                cat_idx = [features.index(c) for c in categorical]
                if not cat_idx:
                    raise ValueError('K-Prototypes requires at least one categorical attribute.')
                fit_labels = model.fit_predict(obj[fit_idx], categorical=cat_idx)
                labels = model.predict(obj, categorical=cat_idx)
                labels[fit_idx] = fit_labels
            else:
                continue
            metrics = evaluate_clustering(matrix_dense, fit_labels)
            metrics['calinski_harabasz'] = float(calinski_harabasz_score(matrix_dense, fit_labels)) if 1 < len(np.unique(fit_labels)) < len(fit_labels) else np.nan
            counts = pd.Series(labels).value_counts()
            metrics.update({'algorithm': name, 'clusters': int(len(counts)), 'execution_time': np.nan,
                            'smallest_cluster_pct': float(counts.min() / len(labels) * 100)})
            outputs[name] = {'labels': labels, 'model': model, 'metrics': metrics, 'fit_indices': fit_idx}
            records.append(metrics)
        except Exception as exc:
            records.append({'algorithm': name, 'silhouette': np.nan, 'davies_bouldin': np.nan,
                            'calinski_harabasz': np.nan, 'stability_ari': np.nan,
                            'smallest_cluster_pct': np.nan, 'execution_time': np.nan, 'error': str(exc)})
    return outputs, rank_models(records)
