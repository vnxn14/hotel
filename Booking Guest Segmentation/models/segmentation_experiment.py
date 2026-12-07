"""Fit and evaluate both versions of each hotel segmentation model."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from evaluation.clustering_metrics import evaluate_clustering
from evaluation.model_comparison import rank_models
from models.clustering_themes import NOMINAL_FEATURES, SEGMENTS, profile_table

try:
    from kmodes.kprototypes import KPrototypes
except ImportError:
    KPrototypes = None


MODEL_DEFAULTS = {
    "K-Means": {"init": "k-means++", "n_init": 20},
    "K-Prototypes": {"gamma": 0.5, "n_init": 3},
    "GMM": {"covariance_type": "diag"},
    "Agglomerative Clustering": {"linkage": "ward"},
}
INTERNAL_METRICS = {
    "silhouette": (False, 0.20),
    "davies_bouldin": (True, 0.20),
    "calinski_harabasz": (False, 0.20),
}
METRICS = INTERNAL_METRICS | {
    "stability_ari": (False, 0.30),
    "execution_time": (True, 0.10),
}
METRIC_PRECISION = {name: 2 if name == "calinski_harabasz" else 4 for name in METRICS}
SEED = 42
FIT_LIMIT = 1000
VALIDATION_LIMIT = 500
EVALUATION_LIMIT = 700
PLOT_LIMIT = 1600
BATCH_SIZE = 2048
FIT_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError)


@dataclass
class EncodedRows:
    matrix: np.ndarray
    categories: np.ndarray


@dataclass
class FeatureTransform:
    attributes: tuple[str, ...]
    numerical: list[str]
    categorical: list[str]
    country_levels: pd.Index | None
    transformer: ColumnTransformer

    @classmethod
    def fit(cls, training, attributes, numeric_weight):
        numerical = [
            column for column in training[list(attributes)].select_dtypes(include=np.number)
            if column not in NOMINAL_FEATURES
        ]
        categorical = [column for column in attributes if column not in numerical]
        levels = None
        if "country" in categorical:
            levels = training["country"].astype(object).fillna("Unknown").astype(str).value_counts().nlargest(20).index
        transformers = []
        if numerical:
            steps = [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
            transformers.append(("num", Pipeline(steps), numerical))
        if categorical:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            transformers.append(("cat", encoder, categorical))
        transformer = ColumnTransformer(
            transformers, remainder="drop", transformer_weights={"num": numeric_weight},
        )
        transform = cls(attributes, numerical, categorical, levels, transformer)
        transformer.fit(transform.normalized(training))
        return transform

    def normalized(self, data):
        selected = data[list(self.attributes)].copy()
        for column in self.categorical:
            values = selected[column].astype(object).where(selected[column].notna(), "Unknown").astype(str)
            if column == "country":
                values = values.where(values.isin(self.country_levels), "Other")
            selected[column] = values
        return selected

    def encode(self, data):
        selected = self.normalized(data)
        matrix = np.asarray(self.transformer.transform(selected), dtype=np.float64)
        return EncodedRows(matrix, selected[self.categorical].to_numpy(dtype=object))

    def project_prototypes(self, prototypes):
        n_numeric = len(self.numerical)
        categories = pd.DataFrame(prototypes[:, n_numeric:], columns=self.categorical)
        encoded = self.transformer.named_transformers_["cat"].transform(categories)
        return np.column_stack((prototypes[:, :n_numeric].astype(float), encoded))


@dataclass
class Partition:
    algorithm: str
    model: object
    labels: np.ndarray
    centers: np.ndarray
    elapsed: float

    def predict(self, rows):
        if self.algorithm == "Agglomerative Clustering":
            return pairwise_distances_argmin(rows.matrix, self.centers)
        if self.algorithm == "K-Prototypes":
            # Match the estimator's default squared numeric distance and gamma-weighted category mismatches.
            prototypes = self.centers
            n_numeric = prototypes.shape[1] - rows.categories.shape[1]
            numerical = rows.matrix[:, :n_numeric]
            costs = np.empty((len(numerical), len(prototypes)))
            for index, prototype in enumerate(prototypes):
                numeric_cost = np.square(numerical - prototype[:n_numeric].astype(float)).sum(axis=1)
                categorical_cost = (rows.categories != prototype[n_numeric:]).sum(axis=1)
                costs[:, index] = numeric_cost + self.model.gamma * categorical_cost
            return costs.argmin(axis=1)
        return self.model.predict(rows.matrix)

    def encoded_centers(self, transform):
        if self.algorithm == "K-Prototypes":
            return transform.project_prototypes(self.centers)
        return self.centers


def fit_partition(algorithm, training, parameters, seed=SEED):
    k = parameters["n_clusters"]
    settings = {name: value for name, value in parameters.items() if name != "n_clusters"}
    inputs = training.matrix
    fit_options = {}
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, random_state=seed, **settings)
    elif algorithm == "GMM":
        model = GaussianMixture(n_components=k, random_state=seed, reg_covar=1e-4, **settings)
    elif algorithm == "Agglomerative Clustering":
        model = AgglomerativeClustering(n_clusters=k, **settings)
    elif algorithm == "K-Prototypes":
        if KPrototypes is None:
            raise ValueError("K-Prototypes requires the kmodes package.")
        n_categorical = training.categories.shape[1]
        n_numeric = settings.pop("n_numeric")
        if not n_numeric or not n_categorical:
            raise ValueError("K-Prototypes requires both numeric and categorical attributes.")
        inputs = np.column_stack((training.matrix[:, :n_numeric].astype(object), training.categories))
        fit_options["categorical"] = list(range(n_numeric, n_numeric + n_categorical))
        model = KPrototypes(n_clusters=k, init="Cao", random_state=seed, **settings)
    else:
        raise ValueError(f"Unsupported algorithm {algorithm!r}.")

    started = perf_counter()
    labels = model.fit_predict(inputs, **fit_options)
    elapsed = perf_counter() - started
    if len(np.unique(labels)) != k:
        raise ValueError(f"The fit returned fewer than {k} distinct clusters.")

    if algorithm == "Agglomerative Clustering":
        centers = np.vstack([inputs[labels == cluster].mean(axis=0) for cluster in range(k)])
    elif algorithm == "GMM":
        centers = model.means_
    elif algorithm == "K-Means":
        centers = model.cluster_centers_
    else:
        centers = model.cluster_centroids_
    return Partition(algorithm, model, labels, centers, elapsed)


@dataclass
class Experiment:
    source: pd.DataFrame
    segment: str
    attributes: tuple[str, ...]
    default_k: int
    transform: FeatureTransform
    fit_rows: np.ndarray
    validation_rows: np.ndarray
    evaluation_rows: np.ndarray
    training: EncodedRows
    validation: EncodedRows
    evaluation: EncodedRows
    stability_samples: list[tuple[EncodedRows, EncodedRows]]
    plot_rows: np.ndarray
    plot_points: np.ndarray
    projection: PCA
    held_out: bool

    @classmethod
    def prepare(cls, source, segment, attributes, default_k=None, fit_limit=FIT_LIMIT):
        spec = SEGMENTS[segment]
        default_k = spec.default_clusters if default_k is None else default_k
        attributes = tuple(attributes)
        n = len(source)
        if len(attributes) < 2 or n <= default_k:
            raise ValueError(f"Select at least two attributes and use at least {default_k + 1} records.")

        order = np.random.default_rng(SEED).permutation(n)
        held_out = n >= max(15, default_k + 6)
        if held_out:
            evaluation_count = min(EVALUATION_LIMIT, max(3, n // 5))
            validation_count = min(VALIDATION_LIMIT, max(3, n // 5))
            evaluation_rows = order[:evaluation_count]
            validation_rows = order[evaluation_count:evaluation_count + validation_count]
            fit_rows = order[evaluation_count + validation_count:][:max(fit_limit, default_k + 1)]
        else:
            fit_rows = validation_rows = evaluation_rows = order

        weight = spec.numeric_weight if set(attributes) == set(spec.attributes) else 1.0
        fit_data = source.iloc[fit_rows]
        transform = FeatureTransform.fit(fit_data, attributes, weight)
        training = transform.encode(fit_data)
        validation = transform.encode(source.iloc[validation_rows]) if held_out else training
        evaluation_data = source.iloc[evaluation_rows]
        evaluation = transform.encode(evaluation_data) if held_out else training
        stability = []
        if held_out:
            for repeat in range(3):
                rng = np.random.default_rng(SEED + 100 + repeat)
                refit_count = min(len(fit_rows), max(default_k + 1, round(len(fit_rows) * 0.8)))
                refit_data = source.iloc[rng.choice(fit_rows, refit_count, replace=False)]
                refit_transform = FeatureTransform.fit(refit_data, attributes, weight)
                stability.append((refit_transform.encode(refit_data), refit_transform.encode(evaluation_data)))

        # A common linear projection places records and fitted centers on the same axes.
        projection = PCA(n_components=min(2, training.matrix.shape[1]), random_state=SEED)
        projection.fit(training.matrix)
        plot_rows = np.sort(order[:min(n, PLOT_LIMIT)])
        plot_points = project(projection, transform.encode(source.iloc[plot_rows]).matrix)
        return cls(
            source, segment, attributes, default_k, transform, fit_rows,
            validation_rows, evaluation_rows, training, validation, evaluation,
            stability, plot_rows, plot_points, projection, held_out,
        )


def project(pca, matrix):
    coordinates = pca.transform(matrix)
    if coordinates.shape[1] == 1:
        coordinates = np.column_stack((coordinates, np.zeros(len(coordinates))))
    return coordinates


def model_parameters(algorithm, experiment, parameters):
    if algorithm == "K-Prototypes":
        return parameters | {"n_numeric": len(experiment.transform.numerical)}
    return parameters


def parameter_grid(algorithm, experiment, k_values):
    defaults = MODEL_DEFAULTS[algorithm]
    alternatives = {
        "K-Means": ({"init": "random"}, {"n_init": 10}),
        "K-Prototypes": ({"gamma": 0.15}, {"gamma": 1.0}),
        "GMM": ({"covariance_type": "spherical"},),
        "Agglomerative Clustering": ({"linkage": "average"}, {"linkage": "complete"}),
    }
    options = alternatives[algorithm]
    if algorithm == "GMM" and experiment.training.matrix.shape[1] <= 24:
        options += ({"covariance_type": "tied"},)
    counts = [experiment.default_k]
    counts.extend(sorted(set(k_values) - {experiment.default_k}))
    max_k = len(experiment.training.matrix) - 1
    if experiment.stability_samples:
        max_k = min(max_k, len(experiment.stability_samples[0][0].matrix) - 1)
    for k in counts:
        if 2 <= k <= max_k:
            for option in ({}, *options):
                yield defaults | option | {"n_clusters": k}


def sampling_stability(algorithm, experiment, parameters):
    predictions = []
    for repeat, (training, holdout) in enumerate(experiment.stability_samples):
        try:
            partition = fit_partition(
                algorithm, training, model_parameters(algorithm, experiment, parameters),
                seed=SEED + repeat,
            )
        except FIT_ERRORS:
            return np.nan
        labels = partition.predict(holdout)
        if not 2 <= len(np.unique(labels)) < len(labels):
            return np.nan
        predictions.append(labels)
    scores = [adjusted_rand_score(left, right) for left, right in combinations(predictions, 2)]
    return float(np.mean(scores)) if scores else np.nan


def evaluate_version(algorithm, experiment, partition, parameters, *, stability=None, include_assignments=False):
    labels = partition.predict(experiment.evaluation) if experiment.held_out else partition.labels
    metrics = evaluate_clustering(experiment.evaluation.matrix, labels, sample_size=None)
    metrics.update(
        algorithm=algorithm, clusters=len(np.unique(partition.labels)),
        stability_ari=sampling_stability(algorithm, experiment, parameters) if stability is None else stability,
        execution_time=partition.elapsed,
    )
    version = {"parameters": parameters, "metrics": metrics, "evaluation_labels": labels}
    if include_assignments:
        assignments = assign_all(experiment, partition)
        clustered = experiment.source.copy(deep=False)
        clustered["cluster"] = assignments
        version.update(
            labels=assignments,
            centers=project(experiment.projection, partition.encoded_centers(experiment.transform)),
            profiles=profile_table(clustered, experiment.segment, attributes=experiment.attributes),
        )
    return version


def check_algorithm(experiment, algorithm):
    if algorithm not in MODEL_DEFAULTS:
        raise ValueError(f"Unsupported algorithm {algorithm!r}.")
    if algorithm == "K-Prototypes" and (
        KPrototypes is None or not experiment.transform.numerical or not experiment.transform.categorical
    ):
        reason = "requires the kmodes package" if KPrototypes is None else "requires both numeric and categorical attributes"
        raise ValueError(f"K-Prototypes {reason}.")

def fit_default_model(experiment, algorithm, *, include_assignments=True):
    """Fit the baseline once for both Default mode and the tuning search."""
    check_algorithm(experiment, algorithm)
    defaults = MODEL_DEFAULTS[algorithm] | {"n_clusters": experiment.default_k}
    with threadpool_limits(limits=1):
        try:
            baseline = fit_partition(algorithm, experiment.training, model_parameters(algorithm, experiment, defaults))
        except FIT_ERRORS as exc:
            metrics = {"algorithm": algorithm, "error": str(exc) or "Default fit failed."}
            return None, {"parameters": defaults, "metrics": metrics}
        default = evaluate_version(
            algorithm, experiment, baseline, defaults, include_assignments=include_assignments,
        )
    return baseline, default


def tune_model(experiment, algorithm, k_values=range(2, 9), *, include_assignments=True, default_fit=None):
    """Select by validation scores, refit independently, then report common holdout scores."""
    if default_fit is None:
        default_fit = fit_default_model(experiment, algorithm, include_assignments=include_assignments)
    with threadpool_limits(limits=1):
        return _tune_model(experiment, algorithm, k_values, include_assignments, default_fit)


def _tune_model(experiment, algorithm, k_values, include_assignments, default_fit):
    baseline, default = default_fit
    defaults = default["parameters"]
    candidates = []
    started = perf_counter()
    for parameters in parameter_grid(algorithm, experiment, k_values):
        row = {"parameters": parameters}
        try:
            if parameters == defaults:
                if baseline is None:
                    raise ValueError(default["metrics"]["error"])
                partition = baseline
            else:
                partition = fit_partition(
                    algorithm, experiment.training, model_parameters(algorithm, experiment, parameters),
                )
            labels = partition.predict(experiment.validation) if experiment.held_out else partition.labels
            row.update(evaluate_clustering(experiment.validation.matrix, labels, sample_size=None))
            if not np.isfinite([row[name] for name in INTERNAL_METRICS]).all():
                row["error"] = "The scoring sample did not contain a valid partition."
        except FIT_ERRORS as exc:
            row["error"] = str(exc)
        candidates.append(row)

    search = rank_models(candidates, INTERNAL_METRICS, METRIC_PRECISION)
    search_seconds = perf_counter() - started
    valid = search[search["rank_score"].notna()]
    result = {"default": default, "search": search, "search_seconds": search_seconds}
    if valid.empty:
        result["tuned"] = {"metrics": {"algorithm": algorithm, "error": "No candidate produced valid validation scores."}}
        return result

    chosen = valid.iloc[0]["parameters"]
    tuned_model = fit_partition(algorithm, experiment.training, model_parameters(algorithm, experiment, chosen))
    stability = default["metrics"].get("stability_ari") if chosen == defaults else None
    result["tuned"] = evaluate_version(
        algorithm, experiment, tuned_model, chosen,
        stability=stability, include_assignments=include_assignments,
    )
    return result


def assign_all(experiment, partition):
    labels = np.empty(len(experiment.source), dtype=np.int32)
    for start in range(0, len(labels), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(labels))
        encoded = experiment.transform.encode(experiment.source.iloc[start:stop])
        labels[start:stop] = partition.predict(encoded)
    labels[experiment.fit_rows] = partition.labels
    return labels


def tune_configurations(source, segment, attributes, k_values=range(2, 9), max_fit_rows=FIT_LIMIT):
    """Return candidate scores for callers of the existing module-specific tuning helpers."""
    with threadpool_limits(limits=1):
        experiment = Experiment.prepare(source, segment, attributes, fit_limit=min(max_fit_rows, FIT_LIMIT))
    records = []
    for algorithm in MODEL_DEFAULTS:
        try:
            result = tune_model(experiment, algorithm, k_values, include_assignments=False)
        except FIT_ERRORS as exc:
            records.append({"algorithm": algorithm, "error": str(exc)})
            continue
        for row in result["search"].to_dict("records"):
            parameters = row["parameters"]
            records.append({"algorithm": algorithm, "n_clusters": parameters["n_clusters"], **row})
    return records
