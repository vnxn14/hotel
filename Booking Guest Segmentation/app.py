from __future__ import annotations

import warnings

if __name__ == "__main__":
    warnings.filterwarnings("ignore")

import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.metrics import pairwise_distances_argmin
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from models.clustering_themes import NOMINAL_FEATURES, SEGMENTS, explain_cluster, feature_label, profile_table
from preprocessing.hotel_bookings import MISSING_CSV_VALUES, add_party_composition, prepare_segmentation_data

try:
    from kmodes.kprototypes import KPrototypes
    KPROTOTYPES_AVAILABLE = True
except Exception:
    KPROTOTYPES_AVAILABLE = False

if __name__ == "__main__":
    st.set_page_config(page_title="Hotel Intelligence System", page_icon="🏨", layout="wide")


EXCLUDED_MODEL_COLUMNS = {
    "is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type",
    "arrival_date", "booking_value", "cluster", "Cluster Name",
}


def model_attributes(df: pd.DataFrame, columns) -> list[str]:
    return [column for column in columns if column in df and column not in EXCLUDED_MODEL_COLUMNS]


def numeric_feature_weight(segment: str, attributes: list[str]) -> float:
    spec = SEGMENTS[segment.lower()]
    return spec.numeric_weight if set(attributes) == set(spec.attributes) else 1.0


def prepare_matrix(
    df: pd.DataFrame, attributes: list[str], max_country_levels: int = 20, *, numeric_weight: float = 1.0
):
    X = df[attributes].copy()
    numeric = [
        column for column in X.select_dtypes(include=np.number)
        if column not in NOMINAL_FEATURES
    ]
    categorical = [column for column in X if column not in numeric]
    for column in categorical:
        X[column] = X[column].astype("object").where(X[column].notna(), "Unknown").astype(str)
        if column == "country":
            top = X[column].value_counts().nlargest(max_country_levels).index
            X[column] = X[column].where(X[column].isin(top), "Other")
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", transformer_weights={"num": numeric_weight})
    matrix = prep.fit_transform(X)
    return X, np.asarray(matrix, dtype=np.float64), numeric, categorical


@st.cache_data(show_spinner=False, max_entries=8)
def tsne_projection(matrix: np.ndarray) -> np.ndarray:
    perplexity = min(100.0, (len(matrix) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca").fit_transform(matrix)


def score_clustering(matrix: np.ndarray, labels: np.ndarray, max_eval_rows: int = 3000) -> dict:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}

    # Stratified sampling guarantees every cluster is represented in the metric sample.
    if len(labels) > max_eval_rows:
        rng = np.random.RandomState(42)
        chosen = []
        remaining = []
        for cluster_id in unique:
            members = np.flatnonzero(labels == cluster_id)
            chosen.append(int(rng.choice(members)))
            remaining.extend(np.setdiff1d(members, chosen[-1:], assume_unique=False).tolist())
        chosen = np.asarray(chosen, dtype=int)
        slots = max(0, max_eval_rows - len(chosen))
        if slots and remaining:
            extra = rng.choice(np.asarray(remaining, dtype=int), size=min(slots, len(remaining)), replace=False)
            chosen = np.concatenate([chosen, extra])
        chosen.sort()
        X_eval = matrix[chosen]
        y_eval = labels[chosen]
    else:
        X_eval = matrix
        y_eval = labels

    if len(np.unique(y_eval)) < 2 or len(np.unique(y_eval)) >= len(y_eval):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    dense_eval = X_eval.toarray() if hasattr(X_eval, "toarray") else np.asarray(X_eval)
    # Compute pairwise distances in chunks to keep the dashboard's memory use bounded.
    with config_context(working_memory=16):
        silhouette = silhouette_score(dense_eval, y_eval)
    return {
        "silhouette": float(silhouette),
        "davies_bouldin": float(davies_bouldin_score(dense_eval, y_eval)),
        "calinski_harabasz": float(calinski_harabasz_score(dense_eval, y_eval)),
    }


SEGMENTATION_MODEL_PARAMETERS = {
    "K-Means": {"init": "k-means++", "n_init": 20},
    "K-Prototypes": {"gamma": 0.5, "n_init": 3},
    "GMM": {"covariance_type": "diag"},
    "Agglomerative Clustering": {"linkage": "ward"},
}


@st.cache_data(show_spinner=False, max_entries=12)
def run_clustering(
    df: pd.DataFrame,
    segment: str,
    algorithm: str,
    k: int | None = None,
    random_state: int = 42,
    sample_limit: int = 8000,
    params: dict | None = None,
    attributes_override: list[str] | None = None,
) -> tuple[pd.DataFrame, dict, object]:
    """Run segmentation with the configured defaults for the selected model."""
    if params is None:
        params = SEGMENTATION_MODEL_PARAMETERS.get(algorithm, {})

    spec = SEGMENTS[segment.lower()]
    requested = spec.attributes if attributes_override is None else attributes_override
    attributes = model_attributes(df, requested)
    if len(attributes) < 2:
        raise ValueError("Not enough available attributes in the dataset for this segmentation.")
    numeric_weight = numeric_feature_weight(segment, attributes)
    X_raw, matrix, numeric, categorical = prepare_matrix(df, attributes, numeric_weight=numeric_weight)
    n = len(df)
    if n < 3:
        raise ValueError("At least three records are required for clustering.")
    k = spec.default_clusters if k is None else int(k)
    if not 2 <= k < n:
        raise ValueError(f"Choose a cluster count from 2 to {n - 1:,}.")
    fit_size = min(n, max(sample_limit, k + 1))
    rng = np.random.RandomState(random_state)
    idx = rng.choice(n, size=fit_size, replace=False) if n > fit_size else np.arange(n)
    sample_matrix = matrix[idx]
    model = None
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, init=params.get("init", "k-means++"), n_init=int(params.get("n_init", 10)), random_state=random_state)
        model.fit(sample_matrix)
        labels = model.predict(matrix)
        evaluation_labels = model.predict(sample_matrix)
    elif algorithm == "GMM":
        model = GaussianMixture(n_components=k, covariance_type=params.get("covariance_type", "diag"), random_state=random_state, reg_covar=1e-4)
        model.fit(np.asarray(sample_matrix, dtype=np.float64))
        labels = model.predict(np.asarray(matrix, dtype=np.float64))
        evaluation_labels = model.predict(np.asarray(sample_matrix, dtype=np.float64))
    elif algorithm == "Agglomerative Clustering":
        linkage = params.get("linkage", "ward")
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        evaluation_labels = model.fit_predict(sample_matrix)
        dense_sample = np.asarray(sample_matrix, dtype=np.float64)
        centers = np.vstack([dense_sample[evaluation_labels == c].mean(axis=0) for c in sorted(np.unique(evaluation_labels))])
        # Approximate labels are only used for records outside the fitted sample.
        labels = pairwise_distances_argmin(matrix, centers)
        labels[idx] = evaluation_labels
    elif algorithm == "K-Prototypes":
        if not KPROTOTYPES_AVAILABLE:
            raise ImportError("K-Prototypes requires the 'kmodes' package. Install it with: pip install kmodes")
        if not numeric or not categorical:
            raise ValueError("K-Prototypes requires both numeric and categorical attributes.")
        raw = X_raw.copy()
        for c in numeric:
            values = pd.to_numeric(raw[c], errors="coerce")
            median = values.median()
            filled = values.fillna(0 if pd.isna(median) else median).to_numpy(dtype=np.float64).reshape(-1, 1)
            scaler = StandardScaler().fit(filled[idx])
            raw[c] = scaler.transform(filled).ravel() * numeric_weight
        for c in categorical:
            raw[c] = raw[c].astype("object").where(raw[c].notna(), "Unknown").astype(str)
        combined = raw.to_numpy(dtype=object)
        cat_idx = [raw.columns.get_loc(c) for c in categorical]
        model = KPrototypes(n_clusters=k, init="Cao", n_init=int(params.get("n_init", 3)), gamma=float(params.get("gamma", 0.5)), verbose=0, random_state=random_state)
        model.fit(combined[idx], categorical=cat_idx)
        labels = model.predict(combined, categorical=cat_idx)
        evaluation_labels = labels[idx]
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    if len(np.unique(labels)) != k:
        raise ValueError("Model did not produce the requested K distinct clusters. Try another K or attributes.")
    metrics = score_clustering(sample_matrix, np.asarray(evaluation_labels))
    counts = pd.Series(labels).value_counts()
    metrics.update({"algorithm": algorithm, "clusters": int(len(counts)), "rows_clustered": int(n),
                    "evaluation_sample": int(len(idx)), "smallest_cluster_pct": float(counts.min() / n * 100)})
    result = df.copy()
    result["cluster"] = labels
    return result, metrics, model


def fit_comparison_model(algorithm: str, X_raw: pd.DataFrame, matrix: np.ndarray,
                         numeric: list[str], categorical: list[str], k: int, seed: int,
                         *, numeric_weight: float = 1.0) -> np.ndarray:
    """Fit one algorithm on the exact same comparison sample and return labels."""
    k = min(max(2, int(k)), max(2, len(matrix) - 1))
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
        return model.fit_predict(matrix)
    if algorithm == "GMM":
        model = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed, reg_covar=1e-4)
        return model.fit_predict(matrix)
    if algorithm == "Agglomerative Clustering":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(matrix)
    if algorithm == "K-Prototypes":
        if not KPROTOTYPES_AVAILABLE:
            raise ImportError("K-Prototypes requires kmodes. Install it with: pip install kmodes")
        if not numeric or not categorical:
            raise ValueError("K-Prototypes requires both numeric and categorical attributes.")
        raw_mix = X_raw.copy()
        for col in numeric:
            values = pd.to_numeric(raw_mix[col], errors="coerce")
            median = values.median()
            filled = values.fillna(0 if pd.isna(median) else median).to_numpy(dtype=np.float64).reshape(-1, 1)
            raw_mix[col] = StandardScaler().fit_transform(filled).ravel() * numeric_weight
        for col in categorical:
            raw_mix[col] = raw_mix[col].astype("object").where(raw_mix[col].notna(), "Unknown").astype(str)
        obj = raw_mix.to_numpy(dtype=object)
        cat_idx = [raw_mix.columns.get_loc(col) for col in categorical]
        model = KPrototypes(n_clusters=k, init="Cao", n_init=3, gamma=0.5, verbose=0, random_state=seed)
        return model.fit_predict(obj, categorical=cat_idx)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def compute_sampling_stability(algorithm: str, X_raw: pd.DataFrame, matrix: np.ndarray,
                               numeric: list[str], categorical: list[str], k: int,
                               repeats: int = 3, base_seed: int = 42,
                               *, numeric_weight: float = 1.0) -> list[float]:
    """Sampling stability: fit on different 80% subsets, compare predictions on a shared 20% holdout."""
    n = len(matrix)
    if n < max(10, k + 2) or repeats < 2:
        return []
    rng = np.random.RandomState(base_seed)
    perm = rng.permutation(n)
    holdout_idx = perm[:max(2, int(round(n * 0.2)))]
    train_pool = perm[len(holdout_idx):]
    if len(train_pool) <= k:
        return []
    predictions = []
    for run_no in range(repeats):
        run_rng = np.random.RandomState(base_seed + 100 + run_no)
        fit_size = min(len(train_pool), max(k + 1, int(round(len(train_pool) * 0.8))))
        fit_idx = run_rng.choice(train_pool, size=fit_size, replace=False)
        X_fit = np.asarray(matrix[fit_idx], dtype=np.float64)
        X_hold = np.asarray(matrix[holdout_idx], dtype=np.float64)
        if algorithm == "K-Means":
            model = KMeans(n_clusters=k, n_init=10, random_state=base_seed + run_no).fit(X_fit)
            pred = model.predict(X_hold)
        elif algorithm == "GMM":
            model = GaussianMixture(n_components=k, covariance_type="diag", random_state=base_seed + run_no, reg_covar=1e-4).fit(X_fit)
            pred = model.predict(X_hold)
        elif algorithm == "Agglomerative Clustering":
            fit_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_fit)
            centers = np.vstack([X_fit[fit_labels == c].mean(axis=0) for c in sorted(np.unique(fit_labels))])
            pred = pairwise_distances_argmin(X_hold, centers)
        elif algorithm == "K-Prototypes":
            if not KPROTOTYPES_AVAILABLE or not numeric or not categorical:
                return []
            raw = X_raw.copy()
            for col in numeric:
                values = pd.to_numeric(raw[col], errors="coerce")
                med = values.median()
                filled = values.fillna(0 if pd.isna(med) else med).to_numpy(dtype=np.float64).reshape(-1, 1)
                scaler = StandardScaler().fit(filled[fit_idx])
                raw[col] = scaler.transform(filled).ravel() * numeric_weight
            for col in categorical:
                raw[col] = raw[col].where(raw[col].notna(), "Unknown").astype(str)
            obj = raw.to_numpy(dtype=object)
            cat_idx = [raw.columns.get_loc(c) for c in categorical]
            model = KPrototypes(n_clusters=k, init="Cao", n_init=3, gamma=0.5, verbose=0, random_state=base_seed + run_no)
            model.fit(obj[fit_idx], categorical=cat_idx)
            pred = model.predict(obj[holdout_idx], categorical=cat_idx)
        else:
            return []
        predictions.append(np.asarray(pred))
    return [float(adjusted_rand_score(predictions[i], predictions[j]))
            for i in range(len(predictions)) for j in range(i + 1, len(predictions))]


def calculate_model_rank(successful: pd.DataFrame) -> pd.DataFrame:
    """Relative composite rank; quality, sampling stability, balance and runtime are explicit."""
    rank = successful.copy()
    specs = {
        "silhouette": (False, 0.20),
        "davies_bouldin": (True, 0.20),
        "calinski_harabasz": (False, 0.20),
        "stability_ari": (False, 0.15),
        "smallest_cluster_pct": (False, 0.15),
        "execution_time": (True, 0.10),
    }
    score = pd.Series(0.0, index=rank.index)
    total_weight = 0.0
    for column, (ascending, weight) in specs.items():
        if column not in rank:
            continue
        values = pd.to_numeric(rank[column], errors="coerce")
        if values.notna().sum() == 0:
            continue
        percentile = values.rank(ascending=ascending, pct=True, method="average")
        score += percentile.fillna(1.0) * weight
        total_weight += weight
    rank["rank_score"] = score / total_weight if total_weight else np.nan
    rank["rank_method"] = "Weighted percentile: internal metrics 60%, sampling stability 15%, cluster balance 15%, runtime 10%"
    return rank.sort_values("rank_score", ascending=True, kind="stable")


if __name__ == "__main__":
    st.markdown("""
    <style>
    .block-container {
        padding-top: 1.5rem;
    }

    .metric-card {
        border: 1px solid #333;
        border-radius: 12px;
        padding: 14px;
    }

    </style>
    """, unsafe_allow_html=True)
    st.title("🏨 Hotel Booking & Guest Intelligence System")
    st.caption("Independent Booking & Guest Clustering • Four Algorithms • Interactive Cluster Visualization")

    with st.sidebar:
        st.header("System Navigation")
        navigation_items = [
            ("Segmentation", "🎯 Segmentation"),
            ("Model Comparison & Reporting", "⚖️ Model Comparison & 📑 Reporting "),
        ]
        if st.session_state.get("active_page") not in {key for key, _ in navigation_items}:
            st.session_state.active_page = "Segmentation"
        for page_key, button_label in navigation_items:
            if st.button(button_label, key=f"nav_{page_key}", use_container_width=True,
                         type="primary" if st.session_state.active_page == page_key else "secondary"):
                st.session_state.active_page = page_key
                st.rerun()
        page = st.session_state.active_page
else:
    page = st.radio(
        "Segmentation view",
        ["Segmentation", "Model Comparison & Reporting"],
        horizontal=True,
        key="segmentation_view",
    )


dataset_path = Path(__file__).resolve().parent / "data" / "hotel_bookings.csv"
try:
    file_status = dataset_path.stat()
    dataset_version = (file_status.st_mtime_ns, file_status.st_size)
    if st.session_state.get("loaded_dataset_version") != dataset_version:
        with st.spinner("Loading booking data..."):
            raw = pd.read_csv(dataset_path, na_values=MISSING_CSV_VALUES)
            if raw.empty:
                raise ValueError("The CSV contains no records.")
            processed, report = prepare_segmentation_data(raw, remove_duplicates=True)
            if processed.empty:
                raise ValueError("No records remain after cleaning.")

        for key in list(st.session_state):
            if key.startswith("segment_"):
                del st.session_state[key]
        st.session_state.update(
            raw_df=raw,
            processed_df=processed,
            preprocessing_report=report,
            loaded_dataset_version=dataset_version,
        )
    if "party_composition" not in st.session_state.processed_df:
        st.session_state.processed_df = add_party_composition(st.session_state.processed_df)
except FileNotFoundError:
    st.error("Add `data/hotel_bookings.csv` to the project and reload the app.")
    page = None
except (OSError, ValueError, TypeError, OverflowError) as exc:
    st.error(f"Could not prepare the hotel bookings dataset. {exc}")
    page = None


if page == "Segmentation":
    segment = st.session_state.get("active_segment", "booking")
    booking_tab, guest_tab = st.columns(2)
    if booking_tab.button("Booking Segmentation", key="open_booking_segmentation", use_container_width=True,
                          type="primary" if segment == "booking" else "secondary"):
        st.session_state.active_segment = "booking"
        st.rerun()
    if guest_tab.button("Guest Segmentation", key="open_guest_segmentation", use_container_width=True,
                        type="primary" if segment == "guest" else "secondary"):
        st.session_state.active_segment = "guest"
        st.rerun()

    spec = SEGMENTS[segment]
    st.subheader(f"{spec.title} Clustering")
    df = st.session_state.processed_df
    defaults = model_attributes(df, spec.attributes)
    safe_options = model_attributes(df, df.columns)
    attribute_key = f"segment_{segment}_attributes"
    saved_selections = st.session_state.get("segment_attribute_selections", {})

    with st.expander("Attribute Selection", expanded=True):
        if attribute_key not in st.session_state:
            st.session_state[attribute_key] = model_attributes(df, saved_selections.get(segment, defaults))
        default_btn, all_btn, remove_btn = st.columns(3)
        if default_btn.button("Default Attributes", key=f"segment_{segment}_defaults", use_container_width=True):
            st.session_state[attribute_key] = defaults
        if all_btn.button("All Attributes", key=f"segment_{segment}_all", use_container_width=True):
            st.session_state[attribute_key] = safe_options
        if remove_btn.button("Remove All Attributes", key=f"segment_{segment}_remove", use_container_width=True):
            st.session_state[attribute_key] = []
        selected = st.multiselect(
            "Select Attributes", options=safe_options, format_func=feature_label, key=attribute_key,
        )
        saved_selections[segment] = selected
        st.session_state.segment_attribute_selections = saved_selections

    algorithm = st.selectbox("Clustering Algorithm", list(SEGMENTATION_MODEL_PARAMETERS))
    cluster_count = st.number_input(
        "Number of Clusters (K)", min_value=2, value=spec.default_clusters, step=1, key=f"segment_{segment}_k"
    )
    model_unavailable = algorithm == "K-Prototypes" and not KPROTOTYPES_AVAILABLE
    if model_unavailable:
        st.warning("K-Prototypes is unavailable. Install the kmodes package to use it.")
    valid_cluster_count = cluster_count < len(df)
    if not valid_cluster_count:
        st.info("Choose a cluster count smaller than the number of records.")
    if st.button(
        f"Run {spec.title} Clustering", type="primary",
        disabled=len(selected) < 2 or not valid_cluster_count or model_unavailable,
    ):
        try:
            clustered, metrics, _ = run_clustering(
                df, segment, algorithm, k=cluster_count, attributes_override=selected,
            )
            profiles = profile_table(clustered, segment, attributes=selected)
        except Exception as exc:
            st.error(f"Clustering failed. {str(exc) or type(exc).__name__}")
        else:
            results = st.session_state.get("segment_results", {})
            results[segment] = {
                "clustered": clustered, "metrics": metrics, "attributes": list(selected), "profiles": profiles, "config": (algorithm, int(cluster_count), tuple(selected)),
            }
            st.session_state.segment_results = results
            st.success("Clustering completed. Results are saved in this session.")

    result = st.session_state.get("segment_results", {}).get(segment)
    if result and result.get("config") != (algorithm, int(cluster_count), tuple(selected)):
        st.info("Settings changed. Run clustering to update the graph and profiles.")
        result = None
    if result:
        clustered = result["clustered"]
        metrics = result["metrics"]
        profiles = result["profiles"]
        selected_attributes = result["attributes"]
        name_map = {
            int(row["Cluster"]): f"{row['Cluster Name']} (Cluster {int(row['Cluster'])})"
            for _, row in profiles.iterrows()
        }
        st.divider()
        st.markdown("#### 2D Interactive Clustering")
        if len(selected_attributes) >= 2:
            try:
                numeric_weight = numeric_feature_weight(segment, selected_attributes)
                _, viz_matrix, _, _ = prepare_matrix(clustered, selected_attributes, numeric_weight=numeric_weight)
                use_tsne = len(viz_matrix) >= 5 and viz_matrix.shape[1] >= 2
                sample_limit = 1600 if use_tsne else 5000
                plot_idx = np.random.RandomState(42).choice(
                    len(viz_matrix), min(sample_limit, len(viz_matrix)), replace=False
                )
                if use_tsne:
                    coords = tsne_projection(viz_matrix[plot_idx])
                    method = "t-SNE"
                else:
                    coords = PCA(n_components=2, random_state=42).fit_transform(viz_matrix[plot_idx])
                    method = "PCA"

                x_axis, y_axis = f"{method} 1", f"{method} 2"
                viz = pd.DataFrame({
                    x_axis: coords[:, 0],
                    y_axis: coords[:, 1],
                    "Cluster": clustered.iloc[plot_idx]["cluster"].map(name_map).to_numpy(),
                    "Record Index": clustered.index.to_numpy()[plot_idx],
                })
                palette = ["#3664B7", "#C17E00", "#248A45", "#B7472A"] if use_tsne else px.colors.qualitative.Set1
                if len(name_map) > len(palette):
                    palette = px.colors.qualitative.Alphabet
                fig = px.scatter(
                    viz, x=x_axis, y=y_axis, color="Cluster",
                    hover_data={"Record Index": True, x_axis: ":.3f", y_axis: ":.3f"},
                    opacity=0.76, title=f"{spec.title} · {metrics['algorithm']} · K={metrics['clusters']} · {method} 2D View",
                    color_discrete_sequence=palette,
                )
                fig.update_traces(marker={"size": 5 if use_tsne else 6})
                centers = viz.groupby("Cluster", sort=False)[[x_axis, y_axis]].mean()
                fig.add_scatter(
                    x=centers[x_axis], y=centers[y_axis], mode="markers", name="Cluster centers",
                    text=centers.index,
                    hovertemplate="%{text}<extra>Center of displayed points</extra>",
                    marker={"color": "#222222", "size": 12, "line": {"color": "white", "width": 1}},
                )
                if use_tsne:
                    fig.update_yaxes(scaleanchor="x", scaleratio=1)
                fig.update_layout(
                    height=650, template="plotly_white",
                    legend_title_text="Cluster Segment",
                    dragmode="pan", margin={"l": 20, "r": 20, "t": 65, "b": 20},
                )
                st.plotly_chart(fig, use_container_width=True, config={
                    "displayModeBar": True, "scrollZoom": True,
                    "displaylogo": False, "responsive": True,
                })
                st.caption(
                    f"{method} shows all {len(plot_idx):,} sampled bookings from {len(clustered):,} clustered records. "
                    "Black points mark the mean position of each displayed cluster."
                )
            except Exception as plot_error:
                st.warning(f"Could not generate the 2D clustering plot: {plot_error}")
        else:
            st.info("Select at least two attributes to display the 2D clustering plot.")

        st.markdown("#### Clustering Evaluation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Silhouette", "N/A" if pd.isna(metrics["silhouette"]) else f"{metrics['silhouette']:.4f}")
        m2.metric("Davies-Bouldin", "N/A" if pd.isna(metrics["davies_bouldin"]) else f"{metrics['davies_bouldin']:.4f}")
        m3.metric("Clusters", metrics["clusters"])
        m4.metric("Smallest Cluster", f"{metrics['smallest_cluster_pct']:.2f}%")

        st.markdown("#### Cluster Profile")
        for ordinal, (_, row) in enumerate(profiles.iterrows(), start=1):
            description, action = explain_cluster(row, segment)
            with st.container(border=True):
                st.markdown(f"**{ordinal:02d} \u00b7 {row['Cluster Name']}**")
                card_left, card_right = st.columns([5, 1])
                with card_left:
                    st.markdown(f"**Cluster {int(row['Cluster'])}**")
                    st.markdown(f"### {int(row['Bookings']):,}")
                    st.caption("Bookings / Records")
                with card_right:
                    st.metric("Share", f"{row['Share (%)']:.2f}%")
                if description:
                    st.write(description)
                st.info(action)
        with st.expander("View Cluster Profile Table"):
            st.dataframe(profiles, use_container_width=True, hide_index=True)
        st.markdown("#### Cluster Assignments (first 100 records)")
        assignment_view = clustered.head(100).copy()
        assignment_view.insert(
            assignment_view.columns.get_loc("cluster") + 1,
            "Cluster Name",
            assignment_view["cluster"].map(name_map),
        )
        st.dataframe(assignment_view, use_container_width=True)

elif page == "Model Comparison & Reporting":
    st.subheader("Model Comparison & Reporting")
    c1, c2, c3 = st.columns(3)
    with c1:
        comparison_scope = st.selectbox(
            "Segmentation Dataset", ["all", *SEGMENTS],
            format_func=lambda key: "Booking + Guest" if key == "all" else SEGMENTS[key].title,
            key="comparison_segment_select",
        )
    with c2:
        default_k = SEGMENTS["booking" if comparison_scope == "all" else comparison_scope].default_clusters
        comparison_k = st.number_input(
            "Number of Clusters (K)", min_value=2, value=default_k, step=1, key=f"compare_k_{comparison_scope}"
        )
    with c3:
        comparison_size = st.number_input("Comparison Sample Size", min_value=3, value=3000, step=1)

    stability_runs = st.select_slider("Reliability Runs (different random seeds)", options=[2, 3, 5], value=3)
    st.caption("Models use the same sample, attributes, K and evaluation matrix within each segment.")
    if not KPROTOTYPES_AVAILABLE:
        st.warning("K-Prototypes is unavailable. Install the kmodes package to use it.")

    source_df = st.session_state.processed_df
    options = model_attributes(source_df, source_df.columns)
    compare_segments = list(SEGMENTS) if comparison_scope == "all" else [comparison_scope]
    feature_settings = {}
    for segment in compare_segments:
        spec = SEGMENTS[segment]
        with st.expander(f"{spec.title} Attributes", expanded=len(compare_segments) == 1):
            columns = st.multiselect(
                "Select Attributes", options=options, default=model_attributes(source_df, spec.attributes),
                format_func=feature_label, key=f"segment_compare_{segment}_attributes",
            )
            if len(columns) >= 2:
                feature_settings[segment] = columns
            else:
                st.info("Select at least two attributes to compare models for this segment.")

    comparison_rows = min(comparison_size, len(source_df))
    valid_comparison_k = comparison_k < comparison_rows
    if not valid_comparison_k:
        st.info("Set K below the number of comparison records. Increase the sample size if needed.")
    comparison_config = (dataset_version, comparison_scope, int(comparison_k), int(comparison_rows), int(stability_runs), tuple((s, tuple(cols)) for s, cols in feature_settings.items()))
    if feature_settings and valid_comparison_k and st.session_state.get("comparison_config") != comparison_config:
        all_results = {}
        progress = st.progress(0, text="Preparing comparison...")
        total_steps = len(feature_settings) * len(SEGMENTATION_MODEL_PARAMETERS)
        step = 0
        for segment, selected_cols in feature_settings.items():
            title = SEGMENTS[segment].title
            seg_df = source_df[selected_cols].copy()
            numeric_weight = numeric_feature_weight(segment, selected_cols)
            X_raw, full_matrix, numeric, categorical = prepare_matrix(seg_df, selected_cols, numeric_weight=numeric_weight)
            rng = np.random.RandomState(42)
            sample_idx = (
                rng.choice(len(seg_df), size=comparison_rows, replace=False)
                if len(seg_df) > comparison_rows else np.arange(len(seg_df))
            )
            sample_raw = X_raw.iloc[sample_idx].reset_index(drop=True)
            sample_matrix = full_matrix[sample_idx]
            model_rows = []
            model_outputs = {}
            for algorithm in SEGMENTATION_MODEL_PARAMETERS:
                step += 1
                progress.progress(step / total_steps, text=f"{title} \u00b7 Running {algorithm}...")
                try:
                    t0 = time.perf_counter()
                    labels = fit_comparison_model(
                        algorithm, sample_raw, sample_matrix, numeric, categorical, comparison_k, 42,
                        numeric_weight=numeric_weight,
                    )
                    elapsed = time.perf_counter() - t0
                    if len(np.unique(labels)) != comparison_k:
                        raise ValueError("Model did not produce the requested number of clusters.")
                    metrics = score_clustering(sample_matrix, labels)
                    unique_labels, counts = np.unique(labels, return_counts=True)
                    metrics.update({"algorithm": algorithm, "clusters": int(len(unique_labels)), "execution_time": elapsed,
                                    "smallest_cluster_pct": float(counts.min() / len(labels) * 100)})
                    stability_scores = compute_sampling_stability(
                        algorithm, sample_raw, sample_matrix, numeric, categorical,
                        comparison_k, repeats=int(stability_runs), base_seed=42, numeric_weight=numeric_weight
                    )
                    metrics["stability_ari"] = float(np.mean(stability_scores)) if stability_scores else np.nan
                    clustered_sample = source_df.iloc[sample_idx].copy().reset_index(drop=True)
                    clustered_sample["cluster"] = labels
                    model_outputs[algorithm] = {"labels": labels, "clustered": clustered_sample, "metrics": metrics, "attributes": selected_cols, "matrix": sample_matrix}
                    model_rows.append(metrics)
                except Exception as exc:
                    model_rows.append({"algorithm": algorithm, "error": str(exc)})
            all_results[segment] = {"table": pd.DataFrame(model_rows), "models": model_outputs, "sample_rows": len(sample_idx), "attributes": selected_cols}
        st.session_state.segment_comparison_results = all_results
        st.session_state.comparison_config = comparison_config
        progress.progress(1.0, text="Comparison completed.")
        st.success("All requested model comparisons have finished. Results are saved in this session.")

    results = st.session_state.get("segment_comparison_results") if feature_settings and valid_comparison_k else None
    if results:
        st.divider()
        for segment, payload in results.items():
            title = SEGMENTS[segment].title
            st.markdown(f"### {title} Results")
            st.caption(f"{payload['sample_rows']:,} common records • {len(payload['attributes'])} selected attributes")
            table = payload["table"].copy()
            if "error" in table.columns:
                failed = table.loc[table["error"].notna(), ["algorithm", "error"]]
                if not failed.empty:
                    st.dataframe(failed, use_container_width=True, hide_index=True)
            successful = table[table["error"].isna()] if "error" in table.columns else table
            if not successful.empty:
                rank = calculate_model_rank(successful)
                display = rank[["algorithm", "silhouette", "davies_bouldin", "calinski_harabasz", "clusters", "execution_time", "stability_ari", "smallest_cluster_pct", "rank_score"]].rename(columns={
                    "algorithm":"Model", "silhouette":"Silhouette ↑", "davies_bouldin":"Davies-Bouldin ↓",
                    "calinski_harabasz":"Calinski-Harabasz ↑", "clusters":"Clusters", "execution_time":"Time (s)",
                    "stability_ari":"Sampling Stability ARI ↑", "smallest_cluster_pct":"Smallest Cluster (%)", "rank_score":"Combined Rank ↓"})
                st.dataframe(display.style.format(precision=4), use_container_width=True)
                winner = rank.iloc[0]
                winner_name = str(winner["algorithm"])
                st.markdown("#### Metric Comparison")
                metric_choice = st.selectbox(f"Metric to visualize — {title}", ["silhouette", "davies_bouldin", "calinski_harabasz", "execution_time", "stability_ari"], key=f"segment_compare_metric_{segment}")
                bar = px.bar(successful, x="algorithm", y=metric_choice, color="algorithm", title=f"{title} \u00b7 {metric_choice.replace('_', ' ').title()}", template="plotly_white")
                bar.update_layout(showlegend=False, xaxis_title="Clustering Algorithm", yaxis_title=metric_choice.replace("_", " ").title())
                st.plotly_chart(bar, use_container_width=True)
                st.markdown(f"#### 🏆 Best model: {winner_name}")
                st.caption(f"Combined rank: {winner['rank_score']:.4f} (lower is better). Best among successful models for the current settings.")
        st.info("Interpretation: Silhouette and Calinski-Harabasz are higher-is-better; Davies-Bouldin is lower-is-better. Sampling Stability ARI compares predictions on a shared holdout after fitting on different training subsets. It is not the same as rerunning on identical data. Metrics are calculated on the same encoded sample within each segmentation.")
    else:
        st.info("Select valid attributes and K to automatically compare models.")
    st.subheader("Reporting")
    st.caption("A visual summary of dataset quality, preprocessing, segmentation results and model comparison.")
    raw_data = st.session_state.raw_df
    processed_data = st.session_state.processed_df

    st.markdown("### Summary Report")
    with st.container(border=True):
        st.markdown("#### Dataset Overview")
        overview = st.columns(4)
        overview[0].metric("Imported Records", f"{len(raw_data):,}")
        overview[1].metric("Processed Records", f"{len(processed_data):,}")
        overview[2].metric("Remaining Missing Cells", f"{int(processed_data.isna().sum().sum()):,}")
        overview[3].metric("Duplicate Rows", f"{int(processed_data.duplicated().sum()):,}")

    with st.container(border=True):
        st.markdown("#### Data Preprocessing Summary")
        prep = st.session_state.get("preprocessing_report")
        if prep:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Original Records", f"{prep.get('original_rows', len(raw_data)):,}")
            p2.metric("Processed Records", f"{prep.get('processed_rows', len(processed_data)):,}")
            p3.metric("Remaining Missing", f"{prep.get('remaining_missing', int(processed_data.isna().sum().sum())):,}")
            removed_rows = max(0, int(prep.get('original_rows', len(raw_data))) - int(prep.get('processed_rows', len(processed_data))))
            p4.metric("Rows Removed", f"{removed_rows:,}")
            actions = prep.get("actions", [])
            if actions:
                st.markdown("**Preprocessing Actions Applied**")
                for action in actions:
                    st.write(f"• {action}")
            else:
                st.caption("No optional preprocessing actions were applied.")
        else:
            st.info("No preprocessing report is available for this dataset.")

    st.markdown("### Segmentation Summary")
    segment_results = st.session_state.get("segment_results", {})
    summary_cols = st.columns(2)
    for column, (segment, spec) in zip(summary_cols, SEGMENTS.items()):
        with column, st.container(border=True):
            st.markdown(f"#### {spec.title} Segmentation")
            result = segment_results.get(segment)
            if result is None:
                st.info("Run this segment to generate its segmentation summary.")
                continue
            metrics = result["metrics"]
            profiles = result["profiles"]
            st.write(f"**{metrics['algorithm']}** \u00b7 {metrics['rows_clustered']:,} records \u00b7 {metrics['clusters']} clusters")
            sil, dbi, size = st.columns(3)
            sil.metric("Silhouette", "N/A" if pd.isna(metrics["silhouette"]) else f"{metrics['silhouette']:.3f}")
            dbi.metric("Davies-Bouldin", "N/A" if pd.isna(metrics["davies_bouldin"]) else f"{metrics['davies_bouldin']:.3f}")
            size.metric("Smallest Cluster", f"{metrics['smallest_cluster_pct']:.2f}%")
            largest = profiles.loc[profiles["Bookings"].idxmax()]
            st.caption(f"Largest cluster \u00b7 {largest['Cluster Name']} \u00b7 {largest['Share (%)']}%")

    for segment, result in segment_results.items():
        with st.container(border=True):
            st.markdown(f"#### {SEGMENTS[segment].title} Cluster Insights")
            profiles = result["profiles"]
            st.dataframe(profiles, use_container_width=True, hide_index=True)
            for _, row in profiles.iterrows():
                description, action = explain_cluster(row, segment)
                with st.container(border=True):
                    st.markdown(f"**{row['Cluster Name']} \u00b7 Cluster {int(row['Cluster'])} \u00b7 {row['Share (%)']}%**")
                    if description:
                        st.write(description)
                    st.success(action)

    comparison = results
    if comparison:
        st.markdown("### Model Comparison Summary")
        for segment, payload in comparison.items():
            with st.container(border=True):
                st.markdown(f"#### {SEGMENTS[segment].title} Model Comparison")
                st.caption(f"{payload['sample_rows']:,} common records · {len(payload['attributes'])} selected attributes")
                table = payload["table"].copy()
                successful = table[table["error"].isna()] if "error" in table.columns else table
                if not successful.empty:
                    rank = calculate_model_rank(successful)
                    winner = rank.iloc[0]
                    table = table.merge(rank[["algorithm", "rank_score"]], on="algorithm", how="left")
                    st.success(f"Best model: {winner['algorithm']} · Combined Rank Score: {winner['rank_score']:.3f}")
                st.dataframe(table, use_container_width=True, hide_index=True)

    st.markdown("### Export Summary")
    summary_lines = [
        "Hotel Booking & Guest Segmentation Report",
        f"Imported records: {len(raw_data)}",
        f"Processed records: {len(processed_data)}",
        f"Missing cells after preprocessing: {int(processed_data.isna().sum().sum())}",
    ]
    for segment, result in segment_results.items():
        metrics = result["metrics"]
        summary_lines.append(
            f"{SEGMENTS[segment].title} | {metrics['algorithm']} | {metrics['clusters']} clusters"
            f" | Silhouette {metrics['silhouette']} | Davies-Bouldin {metrics['davies_bouldin']}"
        )
        for _, row in result["profiles"].iterrows():
            description, _ = explain_cluster(row, segment)
            line = (
                f"  - {row['Cluster Name']} (Cluster {int(row['Cluster'])})"
                f" | {int(row['Bookings']):,} records ({row['Share (%)']}%)"
            )
            if description:
                line += f" | {description}"
            summary_lines.append(line)
    st.download_button("Download Summary Report (TXT)", data="\n".join(summary_lines), file_name="hotel_segmentation_summary.txt", mime="text/plain")

