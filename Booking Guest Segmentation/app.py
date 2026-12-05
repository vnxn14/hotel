from __future__ import annotations

import warnings

if __name__ == "__main__":
    warnings.filterwarnings("ignore")

import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import pairwise_distances_argmin
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from evaluation.clustering_metrics import evaluate_clustering
from evaluation.model_comparison import rank_models
from models.clustering_themes import (
    NOMINAL_FEATURES, SEGMENTS, cluster_suggestion_context, explain_cluster, feature_label, profile_table,
)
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
    df: pd.DataFrame,
    attributes: list[str],
    max_country_levels: int = 20,
    *,
    numeric_weight: float = 1.0,
    fit_rows: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Fit feature transformations on the training rows, then transform all requested rows."""
    X = df[attributes].copy()
    numeric = [column for column in X.select_dtypes(include=np.number) if column not in NOMINAL_FEATURES]
    categorical = [column for column in X if column not in numeric]
    for column in categorical:
        values = X[column].astype("object").where(X[column].notna(), "Unknown").astype(str)
        if column == "country":
            training_values = values if fit_rows is None else values.iloc[fit_rows]
            top = training_values.value_counts().nlargest(max_country_levels).index
            values = values.where(values.isin(top), "Other")
        X[column] = values

    transformers = []
    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipeline, numeric))
    if categorical:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(("cat", encoder, categorical))

    prep = ColumnTransformer(transformers, remainder="drop", transformer_weights={"num": numeric_weight})
    training_frame = X if fit_rows is None else X.iloc[fit_rows]
    prep.fit(training_frame)
    matrix = prep.transform(X)
    return X, np.asarray(matrix, dtype=np.float64), numeric, categorical


@st.cache_data(show_spinner=False, max_entries=8)
def tsne_projection(matrix: np.ndarray) -> np.ndarray:
    perplexity = min(100.0, (len(matrix) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca").fit_transform(matrix)


SEGMENTATION_MODEL_PARAMETERS = {
    "K-Means": {"init": "k-means++", "n_init": 20},
    "K-Prototypes": {"gamma": 0.5, "n_init": 3},
    "GMM": {"covariance_type": "diag"},
    "Agglomerative Clustering": {"linkage": "ward"},
}

AGGLOMERATIVE_SAMPLE_LIMIT = 2000
EVALUATION_SAMPLE_SIZE = 3000
EVALUATION_VERSION = 2


def fit_partition(
    algorithm: str,
    X: pd.DataFrame,
    matrix: np.ndarray,
    numeric: list[str],
    categorical: list[str],
    k: int,
    seed: int,
    *,
    fit_rows: np.ndarray | None = None,
    prediction_rows: np.ndarray | None = None,
    params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, object]:
    """Fit one configured model and return assignment labels and original training labels."""
    if algorithm not in SEGMENTATION_MODEL_PARAMETERS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    settings = SEGMENTATION_MODEL_PARAMETERS[algorithm] | (params or {})
    inputs = matrix
    fit_options = {}

    if algorithm == "K-Means":
        model = KMeans(
            n_clusters=k, init=settings["init"], n_init=int(settings["n_init"]), random_state=seed
        )
    elif algorithm == "GMM":
        model = GaussianMixture(
            n_components=k, covariance_type=settings["covariance_type"], random_state=seed, reg_covar=1e-4
        )
    elif algorithm == "Agglomerative Clustering":
        model = AgglomerativeClustering(n_clusters=k, linkage=settings["linkage"])
    else:
        if not KPROTOTYPES_AVAILABLE:
            raise ImportError("K-Prototypes requires kmodes. Install it with: pip install kmodes")
        if not numeric or not categorical:
            raise ValueError("K-Prototypes requires both numeric and categorical attributes.")
        mixed = X.copy()
        mixed[numeric] = matrix[:, :len(numeric)]
        inputs = mixed.to_numpy(dtype=object)
        fit_options["categorical"] = [mixed.columns.get_loc(column) for column in categorical]
        model = KPrototypes(
            n_clusters=k, init="Cao", n_init=int(settings["n_init"]), gamma=float(settings["gamma"]),
            verbose=0, random_state=seed,
        )

    training = inputs if fit_rows is None else inputs[fit_rows]
    fitted_labels = model.fit_predict(training, **fit_options)
    if fit_rows is None and prediction_rows is None:
        return fitted_labels, fitted_labels, model

    targets = inputs if prediction_rows is None else inputs[prediction_rows]
    if algorithm == "Agglomerative Clustering":
        groups = np.unique(fitted_labels)
        centers = np.vstack([training[fitted_labels == group].mean(axis=0) for group in groups])
        labels = groups[pairwise_distances_argmin(targets, centers)]
    else:
        labels = model.predict(targets, **fit_options)
    return labels, fitted_labels, model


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
    spec = SEGMENTS[segment.lower()]
    requested = spec.attributes if attributes_override is None else attributes_override
    attributes = model_attributes(df, requested)
    if len(attributes) < 2:
        raise ValueError("Not enough available attributes in the dataset for this segmentation.")

    n = len(df)
    if n < 3:
        raise ValueError("At least three records are required for clustering.")
    k = spec.default_clusters if k is None else int(k)
    if not 2 <= k < n:
        raise ValueError(f"Choose a cluster count from 2 to {n - 1:,}.")
    hierarchical = algorithm == "Agglomerative Clustering"
    if hierarchical:
        # Ward linkage allocates pairwise distances with quadratic memory use.
        sample_limit = min(sample_limit, AGGLOMERATIVE_SAMPLE_LIMIT)
    fit_size = min(n, max(sample_limit, k + 1))
    minimum_fit_size = max(250, k + 1)
    rng = np.random.RandomState(random_state)
    numeric_weight = numeric_feature_weight(segment, attributes)

    while True:
        fit_rows = rng.choice(n, size=fit_size, replace=False) if fit_size < n else np.arange(n)
        X, matrix, numeric, categorical = prepare_matrix(
            df, attributes, numeric_weight=numeric_weight, fit_rows=fit_rows
        )
        try:
            labels, fitted_labels, model = fit_partition(
                algorithm, X, matrix, numeric, categorical, k, random_state, fit_rows=fit_rows, params=params
            )
        except MemoryError:
            if not hierarchical or fit_size <= minimum_fit_size:
                raise
            del X, matrix
            fit_size = max(minimum_fit_size, fit_size // 2)
        else:
            break
    if len(np.unique(fitted_labels)) != k:
        raise ValueError("Model did not produce the requested K distinct clusters. Try another K or attributes.")
    labels[fit_rows] = fitted_labels

    evaluation_rows = min(fit_size, max(EVALUATION_SAMPLE_SIZE, k + 1))
    scores = evaluate_clustering(matrix[fit_rows], fitted_labels, sample_size=evaluation_rows)
    counts = pd.Series(labels).value_counts()
    scores.update({
        "algorithm": algorithm,
        "clusters": len(counts),
        "rows_clustered": n,
        "evaluation_sample": evaluation_rows,
        "fit_rows": fit_rows,
        "smallest_cluster_pct": float(counts.min() / n * 100),
    })
    result = df.copy()
    result["cluster"] = labels
    return result, scores, model


def compute_sampling_stability(
    algorithm: str,
    sample: pd.DataFrame,
    attributes: list[str],
    k: int,
    repeats: int = 3,
    base_seed: int = 42,
    *,
    numeric_weight: float = 1.0,
) -> list[float]:
    """Refit on different subsets and compare predictions on a fixed, unseen holdout."""
    n = len(sample)
    if n < max(10, k + 2) or repeats < 2:
        return []
    order = np.random.RandomState(base_seed).permutation(n)
    holdout = order[:max(2, round(n * 0.2))]
    training_pool = order[len(holdout):]
    if len(training_pool) <= k:
        return []

    fit_size = min(len(training_pool), max(k + 1, round(len(training_pool) * 0.8)))
    predictions = []
    for repeat in range(repeats):
        rng = np.random.RandomState(base_seed + 100 + repeat)
        fit_rows = rng.choice(training_pool, size=fit_size, replace=False)
        try:
            X, matrix, numeric, categorical = prepare_matrix(
                sample, attributes, numeric_weight=numeric_weight, fit_rows=fit_rows
            )
            predicted, fitted, _ = fit_partition(
                algorithm, X, matrix, numeric, categorical, k, base_seed + repeat,
                fit_rows=fit_rows, prediction_rows=holdout,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            # A smaller training subset can be unsuitable even when the full sample fits.
            return []
        holdout_clusters = len(np.unique(predicted))
        if len(np.unique(fitted)) != k or not 2 <= holdout_clusters < len(holdout):
            return []
        predictions.append(predicted)

    return [
        float(adjusted_rand_score(left, right))
        for i, left in enumerate(predictions)
        for right in predictions[i + 1:]
    ]


def top_ranked_models(ranked: pd.DataFrame) -> list[str]:
    scores = ranked["rank_score"]
    top = np.isclose(scores, scores.min(), rtol=0.0, atol=1e-12)
    return ranked.loc[top, "algorithm"].tolist()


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


if st.session_state.get("segmentation_evaluation_version") != EVALUATION_VERSION:
    for key in ("segment_results", "segment_comparison_results", "comparison_config"):
        st.session_state.pop(key, None)
    st.session_state.segmentation_evaluation_version = EVALUATION_VERSION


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


suggestion_context = cluster_suggestion_context(st.session_state.processed_df) if page is not None else None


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
    cluster_count = spec.default_clusters
    model_unavailable = algorithm == "K-Prototypes" and not KPROTOTYPES_AVAILABLE
    valid_cluster_count = cluster_count < len(df)
    if model_unavailable:
        st.warning("K-Prototypes is unavailable. Install the kmodes package to use it.")
    elif not valid_cluster_count:
        st.info(f"{spec.title} segmentation needs at least {cluster_count + 1} valid records.")
    elif len(selected) < 2:
        st.info("Select at least two attributes to run segmentation.")

    can_run = len(selected) >= 2 and valid_cluster_count and not model_unavailable
    config = (algorithm, cluster_count, tuple(selected))
    if algorithm == "Agglomerative Clustering":
        config += (AGGLOMERATIVE_SAMPLE_LIMIT,)
    results = st.session_state.setdefault("segment_results", {})
    run_errors = st.session_state.setdefault("segment_run_errors", {})
    result = results.get(segment)
    error = run_errors.get(segment)
    if error is not None and error[0] != config:
        del run_errors[segment]
        error = None
    if can_run and (result is None or result["config"] != config) and error is None:
        try:
            with st.spinner(f"Running {spec.title.lower()} segmentation..."):
                clustered, metrics, _ = run_clustering(
                    df, segment, algorithm, k=cluster_count, attributes_override=selected,
                )
                profiles = profile_table(clustered, segment, attributes=selected)
        except Exception as exc:
            error = (config, str(exc) or type(exc).__name__)
            run_errors[segment] = error
        else:
            result = {
                "clustered": clustered,
                "metrics": metrics,
                "attributes": list(selected),
                "profiles": profiles,
                "config": config,
            }
            results[segment] = result
    if can_run and error is not None:
        st.error(f"Clustering failed. {error[1]}")
    if not can_run or (result is not None and result["config"] != config):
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
                _, viz_matrix, _, _ = prepare_matrix(
                    clustered, selected_attributes, numeric_weight=numeric_weight, fit_rows=metrics.get("fit_rows")
                )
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
        m3.metric("Calinski-Harabasz", "N/A" if pd.isna(metrics["calinski_harabasz"]) else f"{metrics['calinski_harabasz']:.2f}")
        if metrics["algorithm"] == "Agglomerative Clustering" and len(metrics["fit_rows"]) < len(clustered):
            st.caption(
                f"Fitted on {len(metrics['fit_rows']):,} records. Remaining records are assigned "
                "to the nearest fitted cluster center."
            )
        else:
            st.caption(f"Internal metrics use {metrics['evaluation_sample']:,} fitted records.")
        m4.metric("Smallest Cluster", f"{metrics['smallest_cluster_pct']:.2f}%")

        st.markdown("#### Cluster Profile")
        for ordinal, (_, row) in enumerate(profiles.iterrows(), start=1):
            description, action = explain_cluster(row, segment, context=suggestion_context)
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
    if not KPROTOTYPES_AVAILABLE:
        st.warning("K-Prototypes is unavailable. Install the kmodes package to use it.")

    source_df = st.session_state.processed_df
    comparison_rows = min(3000, len(source_df))
    stability_runs = 3
    feature_settings = {}
    for segment, spec in SEGMENTS.items():
        columns = model_attributes(source_df, spec.attributes)
        if comparison_rows <= spec.default_clusters:
            st.info(f"{spec.title} model comparison needs at least {spec.default_clusters + 1} valid records.")
        elif len(columns) < 2:
            st.info(f"{spec.title} model comparison needs at least two available default attributes.")
        else:
            feature_settings[segment] = columns

    comparison_config = (
        dataset_version, comparison_rows, stability_runs,
        tuple((segment, SEGMENTS[segment].default_clusters, tuple(columns))
              for segment, columns in feature_settings.items()),
    )
    if feature_settings and st.session_state.get("comparison_config") != comparison_config:
        all_results = {}
        with st.spinner("Comparing segmentation models..."):
            for segment, selected_cols in feature_settings.items():
                comparison_k = SEGMENTS[segment].default_clusters
                numeric_weight = numeric_feature_weight(segment, selected_cols)
                rng = np.random.RandomState(42)
                sample_idx = (
                    rng.choice(len(source_df), size=comparison_rows, replace=False)
                    if len(source_df) > comparison_rows else np.arange(len(source_df))
                )
                sample = source_df.iloc[sample_idx].reset_index(drop=True)
                sample_raw, sample_matrix, numeric, categorical = prepare_matrix(
                    sample, selected_cols, numeric_weight=numeric_weight
                )
                model_rows = []
                model_outputs = {}
                for algorithm in SEGMENTATION_MODEL_PARAMETERS:
                    try:
                        t0 = time.perf_counter()
                        labels, _, _ = fit_partition(
                            algorithm, sample_raw, sample_matrix, numeric, categorical, comparison_k, 42,
                        )
                        elapsed = time.perf_counter() - t0
                        if len(np.unique(labels)) != comparison_k:
                            raise ValueError("Model did not produce the requested number of clusters.")
                        metrics = evaluate_clustering(sample_matrix, labels, sample_size=None)
                        unique_labels, counts = np.unique(labels, return_counts=True)
                        metrics.update({"algorithm": algorithm, "clusters": int(len(unique_labels)), "execution_time": elapsed,
                                        "smallest_cluster_pct": float(counts.min() / len(labels) * 100)})
                        stability_scores = compute_sampling_stability(
                            algorithm, sample, selected_cols, comparison_k,
                            repeats=int(stability_runs), base_seed=42, numeric_weight=numeric_weight,
                        )
                        metrics["stability_ari"] = float(np.mean(stability_scores)) if stability_scores else np.nan
                        clustered_sample = sample.copy()
                        clustered_sample["cluster"] = labels
                        model_outputs[algorithm] = {"labels": labels, "clustered": clustered_sample, "metrics": metrics, "attributes": selected_cols, "matrix": sample_matrix}
                        model_rows.append(metrics)
                    except Exception as exc:
                        model_rows.append({"algorithm": algorithm, "error": str(exc) or type(exc).__name__})
                all_results[segment] = {"table": pd.DataFrame(model_rows), "models": model_outputs, "sample_rows": len(sample_idx), "attributes": selected_cols}
        st.session_state.segment_comparison_results = all_results
        st.session_state.comparison_config = comparison_config

    results = st.session_state.get("segment_comparison_results") if feature_settings else None
    if results:
        st.divider()
        for segment, payload in results.items():
            title = SEGMENTS[segment].title
            st.markdown(f"### {title} Results")
            st.caption(
                f"{payload['sample_rows']:,} common records | K={SEGMENTS[segment].default_clusters} "
                f"| {len(payload['attributes'])} default attributes"
            )
            table = payload["table"].copy()
            if "error" in table.columns:
                failed = table.loc[table["error"].notna(), ["algorithm", "error"]]
                if not failed.empty:
                    st.dataframe(failed, use_container_width=True, hide_index=True)
            successful = table[table["error"].isna()] if "error" in table.columns else table
            if not successful.empty:
                rank = rank_models(successful)
                display = rank[["algorithm", "silhouette", "davies_bouldin", "calinski_harabasz", "clusters", "execution_time", "stability_ari", "smallest_cluster_pct", "rank_score"]].rename(columns={
                    "algorithm":"Model", "silhouette":"Silhouette ↑", "davies_bouldin":"Davies-Bouldin ↓",
                    "calinski_harabasz":"Calinski-Harabasz ↑", "clusters":"Clusters", "execution_time":"Time (s)",
                    "stability_ari":"Sampling Stability ARI ↑", "smallest_cluster_pct":"Smallest Cluster (%)", "rank_score":"Combined Rank ↓"})
                st.dataframe(display.style.format(precision=4, na_rep="N/A"), use_container_width=True)
                winners = top_ranked_models(rank)
                st.markdown("#### Metric Comparison")
                metric_choice = st.selectbox(f"Metric to visualize — {title}", ["silhouette", "davies_bouldin", "calinski_harabasz", "execution_time", "stability_ari"], key=f"segment_compare_metric_{segment}")
                bar = px.bar(successful, x="algorithm", y=metric_choice, color="algorithm", title=f"{title} \u00b7 {metric_choice.replace('_', ' ').title()}", template="plotly_white")
                bar.update_layout(showlegend=False, xaxis_title="Clustering Algorithm", yaxis_title=metric_choice.replace("_", " ").title())
                st.plotly_chart(bar, use_container_width=True)
                if winners:
                    label = "Top-ranked model" if len(winners) == 1 else "Tied top-ranked models"
                    st.markdown(f"#### {label}: {', '.join(winners)}")
                    st.caption(f"Combined rank: {rank['rank_score'].min():.4f} (lower is better).")
            models = payload["models"]
            if len(models) > 1:
                with st.expander("Model assignment agreement (ARI)"):
                    agreement = []
                    for first, second in combinations(models, 2):
                        ari = adjusted_rand_score(models[first]["labels"], models[second]["labels"])
                        agreement.append({
                            "Model A": first, "Model B": second,
                            "ARI": ari, "Same grouping": ari == 1.0,
                        })
                    st.dataframe(
                        pd.DataFrame(agreement), hide_index=True,
                        column_config={"ARI": st.column_config.NumberColumn(format="%.6f")},
                    )
                    st.caption("ARI of 1 means the same records are grouped together, even if cluster IDs differ.")
        st.info(
            "Silhouette and Calinski-Harabasz favor higher values. Davies-Bouldin favors lower values. "
            "All models in a segment are scored on the same fitted sample and encoded feature space. "
            "Sampling Stability ARI compares repeated fits on a shared unseen holdout. Agglomerative "
            "holdout assignments use the nearest fitted centroid. Each fit learns its own preprocessing."
        )
        st.caption(
            "Combined rank weights: internal metrics 60%, sampling stability 15%, smallest-cluster share "
            "15%, and runtime 10%. Metrics unavailable for every model are omitted and weights rescaled. "
            "A missing metric receives the worst percentile when other models have a score. "
            "Runtime covers fitting and model-specific input preparation."
        )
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
                st.info("Open this segment to generate its segmentation summary.")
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
                description, action = explain_cluster(row, segment, context=suggestion_context)
                with st.container(border=True):
                    st.markdown(f"**{row['Cluster Name']} \u00b7 Cluster {int(row['Cluster'])} \u00b7 {row['Share (%)']}%**")
                    if description:
                        st.write(description)
                    st.info(action)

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
                    rank = rank_models(successful)
                    table = table.merge(rank[["algorithm", "rank_score"]], on="algorithm", how="left")
                    winners = top_ranked_models(rank)
                    if winners:
                        st.success(f"Top ranked: {', '.join(winners)} · Combined Rank Score: {rank['rank_score'].min():.3f}")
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

