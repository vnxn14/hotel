from __future__ import annotations

import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from evaluation.model_comparison import rank_models
from models.clustering_themes import SEGMENTS, cluster_suggestion_context, explain_cluster, feature_label
from models.segmentation_experiment import (
    INTERNAL_METRICS, METRIC_PRECISION, METRICS, MODEL_DEFAULTS, Experiment, fit_default_model, tune_model,
)
from preprocessing.hotel_bookings import MISSING_CSV_VALUES, add_party_composition, prepare_segmentation_data

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    st.set_page_config(page_title="Hotel Intelligence System", page_icon="🏨", layout="wide")


EXCLUDED_MODEL_COLUMNS = {
    "is_canceled", "reservation_status", "reservation_status_date", "assigned_room_type",
    "arrival_date", "booking_value", "cluster", "Cluster Name",
}
METRIC_LABELS = {
    "silhouette": "Silhouette Score ↑",
    "davies_bouldin": "Davies-Bouldin Index ↓",
    "calinski_harabasz": "Calinski-Harabasz Index ↑",
    "stability_ari": "Stability ARI ↑",
    "execution_time": "Fit Runtime (s) ↓",
}
COMPACT_METRIC_LABELS = {
    "silhouette": "Silhouette ↑",
    "davies_bouldin": "Davies-Bouldin ↓",
    "calinski_harabasz": "Calinski-Harabasz ↑",
    "stability_ari": "Stability ARI ↑",
    "execution_time": "Fit Time (s) ↓",
}
BEST_CELL_STYLE = "background-color: #cee8d4; color: #153822"
CENTER_NAMES = {
    "K-Means": "Fitted centroids",
    "K-Prototypes": "Fitted prototypes",
    "GMM": "Fitted component means",
    "Agglomerative Clustering": "Representative means of fitted cluster members",
}
ALGORITHMS = list(MODEL_DEFAULTS)
MODE_LABELS = {"default": "Default", "tuned": "Hyperparameter Tuned"}
PARAMETER_LABELS = {"default": "Default parameters", "tuned": "Best hyperparameters"}


def model_attributes(df, columns):
    return [column for column in columns if column in df and column not in EXCLUDED_MODEL_COLUMNS]


@dataclass
class ModelJobs:
    source: pd.DataFrame
    segment: str
    attributes: tuple[str, ...]
    experiment: Experiment | None = None
    default_futures: dict[str, Future] = field(default_factory=dict)
    tuning_futures: dict[str, Future] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)

    def request(self, algorithms, mode):
        with self.lock:
            executor = training_executor()
            for algorithm in algorithms:
                if algorithm not in self.default_futures:
                    self.default_futures[algorithm] = executor.submit(self.fit_default, algorithm)
            if mode == "default":
                return {algorithm: self.default_futures[algorithm] for algorithm in algorithms}

            for algorithm in algorithms:
                if algorithm not in self.tuning_futures:
                    self.tuning_futures[algorithm] = executor.submit(
                        self.fit_tuned, algorithm, self.default_futures[algorithm],
                    )
            return {algorithm: self.tuning_futures[algorithm] for algorithm in algorithms}

    def fit_default(self, algorithm):
        if self.experiment is None:
            with threadpool_limits(limits=1):
                self.experiment = Experiment.prepare(self.source, self.segment, self.attributes)
        return fit_default_model(self.experiment, algorithm)

    def fit_tuned(self, algorithm, baseline):
        default_fit = baseline.result()
        return tune_model(self.experiment, algorithm, default_fit=default_fit)


@st.cache_resource
def training_executor():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="segmentation")


@st.cache_resource(max_entries=4, show_spinner=False)
def get_model_jobs(path, version, segment, attributes, _source):
    # File identity and revision key the immutable cleaned data passed by the app.
    return ModelJobs(_source, segment, attributes)


@st.fragment(run_every=1)
def show_pending(pending):
    if any(job.done() for job in pending.values()):
        st.rerun()
    work = ", ".join(f"{algorithm} ({MODE_LABELS[mode]})" for algorithm, mode in pending)
    st.info(f"Preparing {work} in the background. You can switch modes, pages or algorithms while it runs.")


def model_results(jobs, algorithms, mode):
    completed, pending = {}, {}
    for algorithm, job in jobs.request(algorithms, mode).items():
        if not job.done():
            pending[algorithm, mode] = job
            continue
        try:
            result = job.result()
            completed[algorithm] = {"default": result[1]} if mode == "default" else result
        except Exception as exc:
            completed[algorithm] = {"error": str(exc) or type(exc).__name__}
    return completed, pending


def select_model_mode(key, initial_mode):
    modes = list(MODE_LABELS)
    return st.radio(
        "Model Mode", modes, index=modes.index(initial_mode), horizontal=True,
        format_func=MODE_LABELS.get, key=key,
    )


def parameters_text(parameters):
    return ", ".join(f"{name}={value}" for name, value in parameters.items())


def metric_text(key, value):
    precision = METRIC_PRECISION[key]
    return f"{value:.{precision}f}" if pd.notna(value) else "N/A"


def show_metric_cards(metrics):
    for column, (key, label) in zip(st.columns(len(METRICS)), METRIC_LABELS.items()):
        column.metric(label, metric_text(key, metrics.get(key)))


def show_method(experiment, *, comparison=False):
    if experiment.held_out:
        st.caption(
            f"Shared samples within this module · {len(experiment.fit_rows):,} training · "
            f"{len(experiment.validation_rows):,} tuning validation · "
            f"{len(experiment.evaluation_rows):,} final evaluation. "
            "Stability ARI averages pairwise agreement on the evaluation rows across three subsample refits."
        )
    else:
        st.caption("This dataset is too small for three disjoint samples. Scores use the fitted rows. Stability ARI is unavailable.")
    if comparison:
        st.caption(
            "Candidates are selected by equal-weight relative ranks for the three internal validation metrics. "
            "The tuned leaderboard uses final evaluation metrics. Silhouette, Davies-Bouldin and Calinski-Harabasz "
            "each count for 20%, Stability ARI counts for 30%, and fit runtime counts for 10%. "
            "Scores use the displayed precision for ties. Lower weighted rank is better. "
            "A missing stability score gets the worst rank if another model has one. "
            "A metric missing for all models is omitted and weights are rescaled. "
            "Fit runtime measures one model fit."
        )


def show_topic_summary(profiles, segment, *, show_chart=False):
    columns = ["Cluster", "Cluster Name", "Bookings"]
    chart_data = profiles.assign(
        **{"Cluster label": profiles["Cluster Name"] + " (Cluster " + profiles["Cluster"].astype(str) + ")"}
    )
    if segment == "booking" and "Cancellation Rate (%)" in profiles:
        st.markdown("##### Observed Cancellations by Cluster")
        columns += ["Known Outcomes", "Canceled Bookings", "Cancellation Rate (%)"]
        if show_chart:
            hover = {
                "Bookings": ":,", "Known Outcomes": ":,", "Canceled Bookings": ":,",
                "Median lead_time": ":.0f", "Top market_segment": True, "Top deposit_type": True,
                "Top arrival_season": True,
            }
            fig = px.bar(
                chart_data.sort_values("Cancellation Rate (%)", ascending=True),
                x="Cancellation Rate (%)", y="Cluster label", orientation="h",
                text="Cancellation Rate (%)", hover_data={key: value for key, value in hover.items() if key in chart_data},
                labels={"Cluster label": "Cluster", "Median lead_time": "Median lead time (days)",
                        "Top market_segment": "Most common market segment", "Top deposit_type": "Most common deposit",
                        "Top arrival_season": "Most common arrival season"},
            )
            fig.update_traces(texttemplate="%{text:.1f}%")
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(fig, width="stretch")
        st.dataframe(profiles[columns], use_container_width=True, hide_index=True)
    if segment == "guest" and "Room-Night Share (%)" in profiles:
        st.markdown("##### Booked Room Nights by Cluster")
        columns += ["Share (%)", "Avg total_stay_nights", "Booked Room Nights", "Room-Night Share (%)"]
        if show_chart:
            hover = {
                "Booked Room Nights": ":,", "Avg total_stay_nights": ":.1f",
                "Top party_composition": True, "Avg weekend_stay_ratio": ":.0%", "Top arrival_season": True,
            }
            fig = px.bar(
                chart_data.sort_values("Room-Night Share (%)", ascending=True).rename(columns={"Share (%)": "Booking Share (%)"}),
                x=["Booking Share (%)", "Room-Night Share (%)"], y="Cluster label", orientation="h", barmode="group",
                hover_data={key: value for key, value in hover.items() if key in chart_data},
                labels={"Cluster label": "Cluster", "value": "Share (%)", "variable": "Metric",
                        "Avg total_stay_nights": "Average stay nights", "Top party_composition": "Most common party",
                        "Avg weekend_stay_ratio": "Average weekend share", "Top arrival_season": "Most common arrival season"},
            )
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(fig, width="stretch")
        st.dataframe(
            profiles[columns].rename(columns={"Share (%)": "Booking Share (%)", "Avg total_stay_nights": "Average Stay Nights"}),
            use_container_width=True, hide_index=True,
        )
        st.caption("Booked room nights include canceled reservations and reflect the stay lengths in the historical booking records.")


def show_profiles(profiles, segment, context):
    st.markdown("#### Cluster Characteristics and Business Insights")
    show_topic_summary(profiles, segment)
    for _, row in profiles.iterrows():
        description, action = explain_cluster(row, segment, context=context)
        with st.container(border=True):
            st.markdown(f"**{row['Cluster Name']} · Cluster {int(row['Cluster'])}**")
            details, share = st.columns([5, 1])
            details.write(f"**{int(row['Bookings']):,} records**")
            share.metric("Share", f"{row['Share (%)']:.2f}%")
            if description:
                st.write(description)
            if row["Distinguishing Characteristics"]:
                st.write(row["Distinguishing Characteristics"])
            st.info(action)
    with st.expander("View Cluster Profile Table"):
        st.dataframe(profiles, use_container_width=True, hide_index=True)


def summary_text(algorithm, model):
    largest = model["profiles"].loc[model["profiles"]["Bookings"].idxmax()]
    return (
        f"{algorithm} produced {model['metrics']['clusters']} clusters across {len(model['labels']):,} records. "
        f"The largest cluster is {largest['Cluster Name']} (Cluster {int(largest['Cluster'])}), "
        f"with {int(largest['Bookings']):,} records ({largest['Share (%)']:.2f}%)."
    )


def show_cluster_charts(experiment, algorithm, model, *, show_distribution=True):
    names = {
        int(row["Cluster"]): f"{row['Cluster Name']} (Cluster {int(row['Cluster'])})"
        for _, row in model["profiles"].iterrows()
    }
    labels = model["labels"]
    colors = ["#3664B7", "#C17E00", "#248A45", "#B7472A"]
    if len(names) > len(colors):
        colors = px.colors.qualitative.Alphabet
    color_map = dict(zip(names.values(), colors))
    plot_rows = experiment.plot_rows
    coordinates = experiment.plot_points
    points = pd.DataFrame({
        "PC1": coordinates[:, 0], "PC2": coordinates[:, 1],
        "Cluster": [names[cluster] for cluster in labels[plot_rows]],
        "Record Index": experiment.source.index.to_numpy()[plot_rows],
    })
    st.markdown("#### Interactive Clustering")
    variance = experiment.projection.explained_variance_ratio_
    view = "2D"
    if len(variance) >= 3:
        view = st.radio(
            "PCA plot dimensions", ["2D", "3D"], horizontal=True,
            key=f"cluster_dimensions_{experiment.segment}",
        )
        st.caption(
            f"2D explains {variance[:2].sum():.1%} of the variance. "
            f"3D explains {variance[:3].sum():.1%}, with PC3 adding {variance[2]:.1%}."
        )
    else:
        st.caption(f"The 2D view explains {variance[:2].sum():.1%} of the variance. This selection has fewer than three PCA components.")

    is_3d = view == "3D"
    scatter = px.scatter_3d if is_3d else px.scatter
    centers = model["centers"]
    axes = {"x": "PC1", "y": "PC2"}
    center_axes = {"x": centers[:, 0], "y": centers[:, 1]}
    if is_3d:
        points["PC3"] = coordinates[:, 2]
        axes["z"] = "PC3"
        center_axes["z"] = centers[:, 2]
    fig = scatter(
        points, **axes, color="Cluster", hover_data={"Record Index": True},
        labels={f"PC{i + 1}": f"PC{i + 1} ({share:.1%})" for i, share in enumerate(variance)},
        opacity=0.76, title=f"{SEGMENTS[experiment.segment].title} · {algorithm} · K={len(names)}",
        color_discrete_map=color_map, category_orders={"Cluster": list(names.values())},
    )
    fig.update_traces(marker={"size": 3 if is_3d else 5})
    add_centers = fig.add_scatter3d if is_3d else fig.add_scatter
    add_centers(
        **center_axes, mode="markers", name=CENTER_NAMES[algorithm],
        text=[names[index] for index in range(len(centers))],
        hovertemplate="%{text}<extra>" + CENTER_NAMES[algorithm] + "</extra>",
        marker={"color": "#222222", "symbol": "diamond", "size": 13, "line": {"color": "white", "width": 1.5}},
    )
    if is_3d:
        fig.update_scenes(aspectmode="data")
    else:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        fig.update_layout(dragmode="pan")
    fig.update_layout(
        height=650, template="plotly_white", legend_title_text="Cluster Segment",
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
    )
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
    st.caption(
        f"PCA projects {len(plot_rows):,} sampled records and the {CENTER_NAMES[algorithm].lower()} "
        "onto the same axes fitted on the shared training sample."
    )
    if algorithm == "Agglomerative Clustering" and len(experiment.fit_rows) < len(labels):
        st.caption("Records outside the training sample are assigned to the nearest representative mean.")

    if not show_distribution:
        return names

    distribution = model["profiles"].assign(
        Segment=model["profiles"]["Cluster"].map(names),
        Share=model["profiles"]["Share (%)"].map(lambda value: f"{value:.2f}%"),
    )
    chart = px.bar(
        distribution, x="Bookings", y="Segment", color="Segment", text="Share", orientation="h",
        color_discrete_map=color_map, template="plotly_white", labels={"Bookings": "Records", "Segment": "Cluster"},
    )
    chart.update_layout(showlegend=False, height=max(260, 45 * len(names) + 80))
    st.markdown("#### Cluster Distribution")
    st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False})
    return names


def show_segmentation(jobs, result, algorithm, mode, context):
    model = result.get(mode, {})
    error = result.get("error") or model.get("metrics", {}).get("error")
    if error:
        st.error(f"{algorithm} · {error}")
        return

    profiles = model["profiles"]
    st.divider()
    st.markdown(f"#### {MODE_LABELS[mode]} Model")
    st.write(f"**{PARAMETER_LABELS[mode]}** · {parameters_text(model['parameters'])}")
    st.write(summary_text(algorithm, model))
    names = show_cluster_charts(jobs.experiment, algorithm, model)
    st.markdown("#### Clustering Evaluation")
    show_metric_cards(model["metrics"])
    show_method(jobs.experiment)

    show_profiles(profiles, jobs.segment, context)
    st.markdown("#### Cluster Assignments (first 100 records)")
    assignments = jobs.source.head(100).copy()
    assignments["cluster"] = model["labels"][:len(assignments)]
    assignments["Cluster Name"] = assignments["cluster"].map(names)
    st.dataframe(assignments, use_container_width=True)


def version_rows(result):
    return [
        {"Model Type": label, **result.get(key, {}).get("metrics", {})}
        for key, label in (("default", "Default"), ("tuned", "Tuned"))
    ]


def highlight_best(column, *, lower_is_better, decimals, distinct_pair=False):
    values = pd.to_numeric(column, errors="coerce").round(decimals)
    valid = values[np.isfinite(values)]
    if valid.empty or (distinct_pair and (len(valid) < 2 or valid.nunique() < 2)):
        return [""] * len(column)
    best = valid.min() if lower_is_better else valid.max()
    return np.where(values.eq(best).fillna(False), BEST_CELL_STYLE, "")


def show_versions(results):
    st.markdown("#### Default vs Tuned Model Performance")
    for offset in range(0, len(ALGORITHMS), 2):
        algorithms = ALGORITHMS[offset:offset + 2]
        for column, algorithm in zip(st.columns(2), algorithms):
            with column:
                show_version(algorithm, results.get(algorithm))


def show_version(algorithm, result):
    st.markdown(f"##### {algorithm}")
    if result is None:
        st.caption("Preparing model results…")
        return

    if "error" in result:
        st.warning(result["error"])
    rows = version_rows(result)
    table = pd.DataFrame(rows, columns=["Model Type", *METRICS])
    table = table.rename(columns=COMPACT_METRIC_LABELS)
    formatted = table.style.format({
        label: f"{{:.{METRIC_PRECISION[key]}f}}" for key, label in COMPACT_METRIC_LABELS.items()
    }, na_rep="N/A")
    for key, label in COMPACT_METRIC_LABELS.items():
        formatted.apply(
            highlight_best, subset=[label], lower_is_better=METRICS[key][0],
            decimals=METRIC_PRECISION[key], distinct_pair=True,
        )
    st.dataframe(formatted, use_container_width=True, hide_index=True)
    for row in rows:
        if row.get("error"):
            st.warning(f"{row['Model Type']} · {row['error']}")
        elif "clusters" in row and not pd.notna(row.get("silhouette")):
            st.caption(f"{row['Model Type']} internal scores are unavailable for its evaluation assignments.")
    tuned = result.get("tuned", {})
    if "parameters" in tuned:
        st.caption(f"Best hyperparameters · {parameters_text(tuned['parameters'])}")


def tuned_rank(results):
    rows = []
    for algorithm, result in results.items():
        metrics = result.get("tuned", {}).get("metrics", {})
        if all(pd.notna(metrics.get(metric)) for metric in INTERNAL_METRICS):
            rows.append({"algorithm": algorithm, **metrics})
    ranked = rank_models(rows, METRICS, METRIC_PRECISION)
    if not ranked.empty:
        ranked["Rank"] = ranked["rank_score"].round(12).rank(method="min").astype(int)
    return ranked


def show_ranking(segment, ranked, complete):
    st.markdown("#### Overall Tuned Model Comparison")
    if not complete:
        st.info("The overall ranking will appear after all four algorithms finish.")
        return []
    if ranked.empty:
        st.info("The common evaluation sample did not produce a valid ranking.")
        return []
    display = ranked.reindex(columns=["Rank", "algorithm", "clusters", *METRICS, "rank_score"])
    display = display.rename(columns=METRIC_LABELS | {
        "algorithm": "Algorithm", "clusters": "Clusters", "rank_score": "Weighted Rank ↓",
    })
    winners = ranked.loc[ranked["Rank"].eq(1), "algorithm"].tolist()
    formatted = display.style.format(
        {label: f"{{:.{METRIC_PRECISION[key]}f}}" for key, label in METRIC_LABELS.items()},
        precision=4, na_rep="N/A",
    )
    for key, label in METRIC_LABELS.items():
        formatted.apply(
            highlight_best, subset=[label], lower_is_better=METRICS[key][0], decimals=METRIC_PRECISION[key],
        )
    formatted.apply(highlight_best, subset=["Rank"], lower_is_better=True, decimals=0)
    formatted.apply(highlight_best, subset=["Weighted Rank ↓"], lower_is_better=True, decimals=4)
    formatted.apply(
        lambda column: np.where(column.isin(winners), BEST_CELL_STYLE, ""),
        subset=["Algorithm"],
    )
    st.dataframe(formatted, use_container_width=True, hide_index=True)
    st.caption("Green marks the best value in each scored column, including ties. Cluster count is descriptive.")
    scope = "among algorithms with valid evaluation scores" if len(ranked) < len(ALGORITHMS) else ""
    st.success(f"Best-performing tuned algorithm{'s' if len(winners) != 1 else ''} · {', '.join(winners)} {scope}".rstrip())
    metric = st.selectbox(
        "Metric to visualize", list(METRICS), format_func=METRIC_LABELS.get,
        key=f"segment_{segment}_comparison_metric",
    )
    chart = px.bar(
        ranked, x="algorithm", y=metric, color="algorithm", template="plotly_white",
        labels={"algorithm": "Clustering Algorithm", metric: METRIC_LABELS[metric]},
    )
    st.plotly_chart(
        chart.update_layout(showlegend=False), use_container_width=True, key=f"segment_{segment}_comparison_chart",
    )
    return winners


def show_assignment_agreement(results):
    labels = {
        algorithm: result.get("tuned", {}).get("evaluation_labels")
        for algorithm, result in results.items()
    }
    available = [algorithm for algorithm in labels if labels[algorithm] is not None]
    if len(available) < 2:
        return
    with st.expander("Model assignment agreement (ARI)"):
        rows = [
            {"Model A": left, "Model B": right, "ARI": adjusted_rand_score(labels[left], labels[right])}
            for left, right in combinations(available, 2)
        ]
        st.dataframe(pd.DataFrame(rows).style.format({"ARI": "{:.6f}"}), hide_index=True)
        st.caption("An ARI of 1 means the tuned models group the common evaluation records identically.")


def show_report(segment, selected, mode, result, results, ranked, winners, context):
    st.markdown(f"### Summary Report · {MODE_LABELS[mode]} Model")
    model = result.get(mode, {})
    error = result.get("error") or model.get("metrics", {}).get("error")
    if error:
        st.warning(f"{selected} · {error}")
        return

    summary = summary_text(selected, model)
    st.write(summary)
    st.write(f"**{PARAMETER_LABELS[mode]}** · {parameters_text(model['parameters'])}")
    show_metric_cards(model["metrics"])
    show_profiles(model["profiles"], segment, context)

    st.markdown("### Final Conclusion")
    if winners:
        conclusion = (
            f"{', '.join(winners)} {'ranks' if len(winners) == 1 else 'rank'} highest "
            f"for {SEGMENTS[segment].title.lower()} segmentation under the published metric weights. "
            f"The profiles above describe {selected} in {MODE_LABELS[mode]} mode."
        )
    elif len(results) == len(ALGORITHMS):
        conclusion = "The selected profiles are available. The shared evaluation produced no overall winner."
    else:
        conclusion = "The selected profiles are available. The overall ranking is still being calculated."
    st.write(conclusion)

    preparation = st.session_state.preprocessing_report
    lines = [
        f"{SEGMENTS[segment].title} Segmentation Report",
        f"Imported records · {preparation['original_rows']:,}",
        f"Processed records · {preparation['processed_rows']:,}",
        f"Missing cells after preprocessing · {preparation['remaining_missing']:,}",
        f"Model mode · {MODE_LABELS[mode]}",
        f"Model attributes · {model['profiles']['Selected Attributes'].iloc[0]}",
        summary,
        f"{PARAMETER_LABELS[mode]} · " + parameters_text(model["parameters"]),
        "", "Default vs Tuned Model Performance",
    ]
    for algorithm, outcome in results.items():
        lines.append(algorithm)
        if "error" in outcome:
            lines.append(outcome["error"])
        for row in version_rows(outcome):
            metrics = " | ".join(f"{METRIC_LABELS[key]} {metric_text(key, row.get(key))}" for key in METRICS)
            lines.append(f"{row['Model Type']} · {row.get('error', metrics)}")
        if "search_seconds" in outcome:
            lines.append(f"Search runtime {outcome['search_seconds']:.2f} s")
        if "parameters" in outcome.get("tuned", {}):
            lines.append("Best hyperparameters · " + parameters_text(outcome["tuned"]["parameters"]))
    if len(results) == len(ALGORITHMS) and not ranked.empty:
        lines.extend(["", "Overall Tuned Model Comparison"])
        for _, row in ranked.iterrows():
            lines.append(f"{row['Rank']}. {row['algorithm']} · weighted rank {row['rank_score']:.4f}")
    lines.extend(["", "Cluster Characteristics and Business Insights"])
    for _, row in model["profiles"].iterrows():
        facts, recommendations = explain_cluster(row, segment, context=context)
        lines.extend([
            f"{row['Cluster Name']} (Cluster {int(row['Cluster'])}) · "
            f"{int(row['Bookings']):,} records ({row['Share (%)']:.2f}%)",
            facts, row["Distinguishing Characteristics"], recommendations.replace("**", ""),
        ])
        if segment == "booking" and pd.notna(row.get("Cancellation Rate (%)")):
            lines.append(
                f"Observed cancellations · {row['Canceled Bookings']:,} of {row['Known Outcomes']:,} "
                f"known outcomes ({row['Cancellation Rate (%)']:.2f}%)"
            )
        if segment == "guest" and pd.notna(row.get("Room-Night Share (%)")):
            lines.append(
                f"Booked room nights · {row['Booked Room Nights']:,.0f} "
                f"({row['Room-Night Share (%)']:.2f}% of all booked room nights)"
            )
    lines.extend(["", "Final Conclusion", conclusion])
    st.download_button(
        "Download Summary Report (TXT)", data="\n".join(lines),
        file_name=f"hotel_{segment}_{mode}_segmentation_summary.txt", mime="text/plain",
        key=f"segment_{segment}_report_download",
    )


def show_comparison_section(segment, df, path, version, context):
    spec = SEGMENTS[segment]
    st.subheader(f"{spec.title} Segmentation")
    selections = st.session_state.get("segment_attribute_selections", {})
    selected = model_attributes(df, selections.get(segment, spec.attributes))
    if len(df) <= spec.default_clusters:
        st.info(f"{spec.title} segmentation needs at least {spec.default_clusters + 1} valid records.")
        return
    if len(selected) < 2:
        st.info(f"Select at least two attributes on the {spec.title} Segmentation page.")
        return

    st.caption("Model attributes · " + ", ".join(map(feature_label, selected)))
    jobs = get_model_jobs(str(path), version, segment, tuple(selected), df)
    algorithms = sorted(ALGORITHMS, key=lambda name: name == "K-Prototypes")
    completed, pending = model_results(jobs, algorithms, "tuned")
    results = {algorithm: completed[algorithm] for algorithm in ALGORITHMS if algorithm in completed}
    if pending:
        show_pending(pending)
    if jobs.experiment is not None:
        with st.expander("Evaluation methodology"):
            show_method(jobs.experiment, comparison=True)

    show_versions(results)
    ranked = tuned_rank(results)
    winners = show_ranking(segment, ranked, len(results) == len(ALGORITHMS))
    show_assignment_agreement(results)

    with st.expander(f"{spec.title} Report"):
        default_algorithm = st.session_state.get("segment_algorithms", {}).get(segment, ALGORITHMS[0])
        chosen = st.selectbox(
            "Report Algorithm", ALGORITHMS, index=ALGORITHMS.index(default_algorithm),
            key=f"segment_report_{segment}_algorithm",
        )
        initial_mode = st.session_state.get("segment_model_modes", {}).get(segment, "tuned")
        mode = select_model_mode(f"segment_report_{segment}_model_mode", initial_mode)
        report_result = results.get(chosen)
        if mode == "default":
            defaults, pending_default = model_results(jobs, [chosen], mode)
            report_result = defaults.get(chosen)
            if pending_default:
                show_pending(pending_default)
        if report_result is None:
            st.info("The report will appear when the selected model is ready.")
        else:
            show_report(segment, chosen, mode, report_result, results, ranked, winners, context)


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
elif __name__ == "segmentation_eda":
    page = "Segmentation EDA"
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


suggestion_context = cluster_suggestion_context(st.session_state.processed_df) if page is not None else None


if page == "Segmentation EDA":
    df = st.session_state.processed_df
    booking_eda, guest_eda = st.tabs(["Booking Clusters", "Guest Clusters"])
    for segment, tab in zip(("booking", "guest"), (booking_eda, guest_eda)):
        with tab:
            spec = SEGMENTS[segment]
            st.subheader(spec.topic)
            attributes = tuple(model_attributes(df, spec.attributes))
            st.caption("K-Means attributes · " + ", ".join(map(feature_label, attributes)))
            if len(attributes) != len(spec.attributes) or len(df) <= spec.default_clusters:
                st.info("This topic needs all its default attributes and more valid records than clusters.")
                continue
            run_key = f"overview_run_{segment}_clusters"
            if st.button("Load Cluster Summary", key=f"overview_load_{segment}_clusters"):
                st.session_state[run_key] = dataset_version
            if st.session_state.get(run_key) != dataset_version:
                continue
            jobs = get_model_jobs(str(dataset_path), dataset_version, segment, attributes, df)
            results, pending = model_results(jobs, ["K-Means"], "default")
            if pending:
                show_pending(pending)
            result = results.get("K-Means")
            if result is not None:
                model = result.get("default", {})
                error = result.get("error") or model.get("metrics", {}).get("error")
                if error:
                    st.error(error)
                else:
                    show_cluster_charts(jobs.experiment, "K-Means", model, show_distribution=False)
                    show_topic_summary(model["profiles"], segment, show_chart=True)

elif page == "Segmentation":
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
    st.subheader(spec.topic)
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

    preferences = st.session_state.setdefault("segment_algorithms", {})
    previous = preferences.get(segment, ALGORITHMS[0])
    algorithm = st.selectbox(
        "Clustering Algorithm", ALGORITHMS, index=ALGORITHMS.index(previous), key=f"segment_{segment}_algorithm",
    )
    preferences[segment] = algorithm
    modes = st.session_state.setdefault("segment_model_modes", {})
    mode = select_model_mode(f"segment_{segment}_model_mode", modes.get(segment, "tuned"))
    modes[segment] = mode
    if len(df) <= spec.default_clusters:
        st.info(f"{spec.title} segmentation needs at least {spec.default_clusters + 1} valid records.")
    elif len(selected) < 2:
        st.info("Select at least two attributes to run segmentation.")
    else:
        jobs = get_model_jobs(str(dataset_path), dataset_version, segment, tuple(selected), df)
        results, pending = model_results(jobs, [algorithm], mode)
        if pending:
            show_pending(pending)
        if algorithm in results:
            show_segmentation(jobs, results[algorithm], algorithm, mode, suggestion_context)

elif page == "Model Comparison & Reporting":
    st.header("Model Comparison & Reporting")
    df = st.session_state.processed_df
    for index, segment in enumerate(("booking", "guest")):
        if index:
            st.divider()
        with st.container():
            show_comparison_section(segment, df, dataset_path, dataset_version, suggestion_context)
