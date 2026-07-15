from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tqdm.auto import tqdm

from core.types import ClusterResult


@dataclass(frozen=True)
class TauConsensusDiagnostics:
    tau_diagnostics: pd.DataFrame
    tau_consensus_clusters: dict[float, ClusterResult]
    tau_consensus_linkages: dict[float, np.ndarray]
    tau_consensus_distances: dict[float, pd.DataFrame]
    tau_cluster_details: dict[float, pd.DataFrame]


@dataclass(frozen=True)
class SelectedTauConsensusClusters:
    selected_tau: float
    selected_consensus_clusters: ClusterResult
    selected_consensus_linkage: np.ndarray
    selected_consensus_distance: pd.DataFrame
    selected_cluster_details: pd.DataFrame
    retained_cluster_ids: list[int]
    retained_clusters: ClusterResult


@dataclass(frozen=True)
class RollingCorrelationThresholdSelection:
    selected_min_correlation: float
    diagnostics: pd.DataFrame


def correlation_dissimilarity(log_prices: pd.DataFrame) -> pd.DataFrame:
    """Distance matrix defined as 1 - abs(correlation)."""
    correlations = log_prices.corr()
    dissimilarity = 1.0 - correlations.abs()
    dissimilarity.columns = log_prices.columns
    dissimilarity.index = log_prices.columns
    return dissimilarity


def correlation_distance(
    returns: pd.DataFrame,
    *,
    method: str = "spearman",
) -> pd.DataFrame:
    """Correlation distance d_ij = sqrt(2 * (1 - rho_ij))."""
    if returns.shape[1] < 2:
        raise ValueError("At least two assets are required for clustering.")
    correlations = returns.corr(method=method).reindex(index=returns.columns, columns=returns.columns)
    correlations = correlations.astype(float).fillna(0.0).clip(lower=-1.0, upper=1.0)
    correlation_values = correlations.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(correlation_values, 1.0)
    distances = np.sqrt(np.maximum(2.0 * (1.0 - correlation_values), 0.0))
    np.fill_diagonal(distances, 0.0)
    return pd.DataFrame(distances, index=returns.columns, columns=returns.columns)


def remove_outlier_assets(
    log_prices: pd.DataFrame,
    *,
    fraction: float = 0.03,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Remove assets with the largest average correlation distance.

    This preserves the original methodology while keeping the logic explicit.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("fraction must lie in [0, 1).")
    dissimilarity = correlation_dissimilarity(log_prices)
    avg_distance = dissimilarity.mean(axis=0)
    n_outliers = int(len(avg_distance) * fraction)
    if n_outliers == 0:
        kept_assets = avg_distance.index.tolist()
        return log_prices.loc[:, kept_assets], kept_assets, []
    cutoff = avg_distance.nlargest(n_outliers).min()
    kept_assets = avg_distance[avg_distance < cutoff].index.tolist()
    removed_assets = avg_distance[avg_distance >= cutoff].index.tolist()
    return log_prices.loc[:, kept_assets], kept_assets, removed_assets


def _build_cluster_result(labels: pd.Series) -> ClusterResult:
    ordered_labels = labels.sort_values(kind="stable")
    counts = Counter(ordered_labels.tolist())
    distribution = tuple(counts[cluster_id] for cluster_id in sorted(counts))
    return ClusterResult(
        labels=labels,
        sort_order=tuple(ordered_labels.index.tolist()),
        distribution=distribution,
    )


def select_rolling_correlation_threshold(
    returns: pd.DataFrame,
    *,
    candidate_min_correlations: Iterable[float],
    window_size: int = 180,
    step_size: int = 1,
    correlation_method: str = "pearson",
    linkage_method: str = "complete",
    show_progress: bool = False,
) -> RollingCorrelationThresholdSelection:
    """Choose the rolling correlation cut by dynamic consistency diagnostics."""
    # Inspired by Xu et al. (2018), "Efficient construction of threshold networks of stock markets"
    # https://arxiv.org/abs/1803.06223
    # They choose a correlation threshold by maximizing dynamic consistency between changes in
    # the full correlation matrix and changes in a threshold network. Here the same principle is
    # adapted to threshold-based hierarchical cluster partitions instead of graph adjacency matrices.
    candidate_values = tuple(float(value) for value in candidate_min_correlations)
    if not candidate_values:
        raise ValueError("candidate_min_correlations cannot be empty.")
    if min(candidate_values) < -1.0 or max(candidate_values) > 1.0:
        raise ValueError("candidate_min_correlations must lie in [-1, 1].")

    returns = returns.dropna(axis=0, how="any").copy()
    if window_size < 2:
        raise ValueError("window_size must be at least 2.")
    if len(returns) < window_size + step_size:
        raise ValueError("returns must contain at least window_size + step_size observations.")
    if step_size < 1:
        raise ValueError("step_size must be positive.")
    if returns.shape[1] < 2:
        raise ValueError("At least two assets are required for threshold selection.")

    matrix_changes: list[float] = []
    structure_changes = {value: [] for value in candidate_values}
    cluster_counts = {value: [] for value in candidate_values}
    min_cluster_sizes = {value: [] for value in candidate_values}
    largest_cluster_sizes = {value: [] for value in candidate_values}
    previous_correlation: np.ndarray | None = None
    previous_partition = {value: None for value in candidate_values}

    rolling_positions = list(range(window_size, len(returns) + 1, step_size))
    if show_progress:
        rolling_positions = tqdm(
            rolling_positions,
            total=len(rolling_positions),
            desc="Rolling threshold consistency",
        )

    for end_position in rolling_positions:
        window = returns.iloc[end_position - window_size : end_position]
        correlation = window.corr(method=correlation_method).reindex(index=returns.columns, columns=returns.columns)
        correlation_values = correlation.astype(float).fillna(0.0).clip(lower=-1.0, upper=1.0).to_numpy(copy=True)
        np.fill_diagonal(correlation_values, 1.0)

        if previous_correlation is not None:
            matrix_changes.append(float(np.linalg.norm(correlation_values - previous_correlation)))

        distance_values = np.sqrt(np.maximum(2.0 * (1.0 - correlation_values), 0.0))
        np.fill_diagonal(distance_values, 0.0)
        linkage_matrix = linkage(squareform(distance_values, checks=False), method=linkage_method)

        for min_correlation in candidate_values:
            distance_cut = float(np.sqrt(max(2.0 * (1.0 - min_correlation), 0.0)))
            labels = fcluster(linkage_matrix, t=distance_cut, criterion="distance")
            partition = (labels[:, None] == labels[None, :]).astype(float)

            if previous_partition[min_correlation] is not None:
                structure_changes[min_correlation].append(
                    float(np.linalg.norm(partition - previous_partition[min_correlation]))
                )

            counts = np.bincount(labels)[1:]
            cluster_counts[min_correlation].append(int(len(counts)))
            min_cluster_sizes[min_correlation].append(int(counts.min()))
            largest_cluster_sizes[min_correlation].append(int(counts.max()))
            previous_partition[min_correlation] = partition

        previous_correlation = correlation_values

    def _safe_pearson(left: list[float], right: list[float]) -> float:
        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        if len(left_array) < 2 or np.isclose(left_array.std(), 0.0) or np.isclose(right_array.std(), 0.0):
            return float("nan")
        return float(np.corrcoef(left_array, right_array)[0, 1])

    rows: list[dict[str, object]] = []
    for min_correlation in candidate_values:
        rows.append(
            {
                "min_correlation": min_correlation,
                "distance_cut": float(np.sqrt(max(2.0 * (1.0 - min_correlation), 0.0))),
                "dynamic_consistency": _safe_pearson(matrix_changes, structure_changes[min_correlation]),
                "average_clusters_per_window": float(np.mean(cluster_counts[min_correlation])),
                "median_clusters_per_window": float(np.median(cluster_counts[min_correlation])),
                "average_min_cluster_size": float(np.mean(min_cluster_sizes[min_correlation])),
                "average_largest_cluster_size": float(np.mean(largest_cluster_sizes[min_correlation])),
            }
        )

    diagnostics = pd.DataFrame(rows)
    selectable = diagnostics["dynamic_consistency"].replace([np.inf, -np.inf], np.nan)
    if selectable.notna().any():
        selected_index = selectable.idxmax()
    else:
        selected_index = diagnostics["min_correlation"].sub(diagnostics["min_correlation"].median()).abs().idxmin()
    selected_min_correlation = float(diagnostics.loc[selected_index, "min_correlation"])
    diagnostics["selected"] = diagnostics["min_correlation"] == selected_min_correlation

    return RollingCorrelationThresholdSelection(
        selected_min_correlation=selected_min_correlation,
        diagnostics=diagnostics,
    )


def rolling_window_threshold_hierarchical_clustering(
    returns: pd.DataFrame,
    *,
    min_correlation: float,
    window_size: int = 180,
    step_size: int = 1,
    correlation_method: str = "spearman",
    linkage_method: str = "complete",
    show_progress: bool = False,
) -> pd.DataFrame:
    """Store rolling labels after cutting each dendrogram by a minimum correlation."""
    if not -1.0 <= min_correlation <= 1.0:
        raise ValueError("min_correlation must lie in [-1, 1].")

    returns = returns.dropna(axis=0, how="any").copy()
    if window_size < 2:
        raise ValueError("window_size must be at least 2.")
    if len(returns) < window_size:
        raise ValueError("returns has fewer observations than the rolling window size.")
    if step_size < 1:
        raise ValueError("step_size must be positive.")

    assets = returns.columns.tolist()
    rolling_positions = list(range(window_size, len(returns) + 1, step_size))
    window_ends = returns.index[[position - 1 for position in rolling_positions]]
    labels_frame = pd.DataFrame(index=window_ends, columns=assets, dtype="int64")
    distance_threshold = float(np.sqrt(max(2.0 * (1.0 - min_correlation), 0.0)))

    if show_progress:
        rolling_positions = tqdm(rolling_positions, total=len(window_ends), desc="Rolling dendrograms")

    for end_position in rolling_positions:
        window = returns.iloc[end_position - window_size : end_position]
        window_end = returns.index[end_position - 1]
        distance = correlation_distance(window, method=correlation_method)
        condensed = squareform(distance.to_numpy(dtype=float), checks=False)
        linkage_matrix = linkage(condensed, method=linkage_method)
        labels = fcluster(linkage_matrix, t=distance_threshold, criterion="distance")
        labels_frame.loc[window_end, assets] = labels.astype(int)

    return labels_frame


def build_co_clustering_matrix(labels_frame: pd.DataFrame) -> pd.DataFrame:
    """Build one S_ij matrix from rolling cluster memberships."""
    if labels_frame.empty:
        raise ValueError("labels_frame cannot be empty.")
    assets = labels_frame.columns.tolist()
    counts = np.zeros((len(assets), len(assets)), dtype=float)
    for labels in labels_frame.to_numpy(dtype=int):
        counts += labels[:, None] == labels[None, :]
    matrix = counts / len(labels_frame)
    np.fill_diagonal(matrix, 1.0)
    return pd.DataFrame(matrix, index=assets, columns=assets)


def threshold_consensus_clusters_from_co_clustering(
    co_clustering: pd.DataFrame,
    *,
    tau: float,
    linkage_method: str = "complete",
) -> tuple[ClusterResult, np.ndarray, pd.DataFrame]:
    """Cut a consensus dendrogram at distance 1 - tau."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must lie in [0, 1].")
    consensus_distance_values = 1.0 - co_clustering.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(consensus_distance_values, 0.0)
    consensus_distance = pd.DataFrame(
        consensus_distance_values,
        index=co_clustering.index,
        columns=co_clustering.columns,
    )
    condensed = squareform(consensus_distance_values, checks=False)
    linkage_matrix = linkage(condensed, method=linkage_method)
    labels_array = fcluster(linkage_matrix, t=1.0 - tau, criterion="distance")
    labels = pd.Series(labels_array, index=co_clustering.index, name="cluster")
    return _build_cluster_result(labels), linkage_matrix, consensus_distance


def cluster_stability_details(
    cluster_result: ClusterResult,
    co_clustering: pd.DataFrame,
    *,
    tau: float,
    min_cluster_size: int = 1,
) -> pd.DataFrame:
    """Summarize consensus clusters and mark clusters retained downstream."""
    rows: list[dict[str, object]] = []
    for cluster_id in sorted(cluster_result.labels.unique().tolist()):
        assets = cluster_result.assets_in_cluster(cluster_id)
        if len(assets) < 2:
            average_internal_stability = float("nan")
            min_pairwise_stability = float("nan")
        else:
            stability_values = co_clustering.loc[assets, assets].to_numpy(dtype=float)
            upper_triangle = stability_values[np.triu_indices(len(assets), k=1)]
            average_internal_stability = float(upper_triangle.mean())
            min_pairwise_stability = float(upper_triangle.min())

        retained = (
            len(assets) >= min_cluster_size
            and pd.notna(min_pairwise_stability)
            and min_pairwise_stability + 1e-12 >= tau
        )
        rows.append(
            {
                "cluster": cluster_id,
                "n_assets": len(assets),
                "min_pairwise_stability": min_pairwise_stability,
                "average_internal_stability": average_internal_stability,
                "retained_for_downstream_models": retained,
                "assets": ", ".join(assets),
            }
        )
    return pd.DataFrame(rows)


def build_tau_consensus_diagnostics(
    co_clustering: pd.DataFrame,
    *,
    candidate_taus: Iterable[float],
    linkage_method: str = "complete",
    min_cluster_size: int = 1,
) -> TauConsensusDiagnostics:
    """Evaluate all candidate tau cuts without selecting the final tau."""
    # Inspired by Fred and Jain (2005), "Combining multiple clusterings using evidence accumulation"
    # https://doi.org/10.1109/TPAMI.2005.113
    # Rolling-window cluster labels are converted into a co-clustering stability matrix S, where
    # S_ij is the fraction of windows in which assets i and j were assigned to the same cluster.
    # The fixed consensus clusters are then built from the stability distance D_ij = 1 - S_ij.
    tau_values = tuple(float(tau) for tau in candidate_taus)
    if not tau_values:
        raise ValueError("candidate_taus cannot be empty.")

    tau_consensus_clusters: dict[float, ClusterResult] = {}
    tau_consensus_linkages: dict[float, np.ndarray] = {}
    tau_consensus_distances: dict[float, pd.DataFrame] = {}
    tau_cluster_details: dict[float, pd.DataFrame] = {}
    diagnostic_rows: list[dict[str, object]] = []

    for tau in tau_values:
        cluster_result, linkage_matrix, consensus_distance = threshold_consensus_clusters_from_co_clustering(
            co_clustering,
            tau=tau,
            linkage_method=linkage_method,
        )
        details = cluster_stability_details(
            cluster_result,
            co_clustering,
            tau=tau,
            min_cluster_size=min_cluster_size,
        )
        retained_details = details.loc[details["retained_for_downstream_models"]]

        tau_consensus_clusters[tau] = cluster_result
        tau_consensus_linkages[tau] = linkage_matrix
        tau_consensus_distances[tau] = consensus_distance
        tau_cluster_details[tau] = details
        diagnostic_rows.append(
            {
                "tau": tau,
                "distance_cut": 1.0 - tau,
                "n_clusters": len(details),
                "cluster_size_distribution": ", ".join(str(size) for size in cluster_result.distribution),
                "n_retained_clusters": len(retained_details),
                "retained_assets": int(retained_details["n_assets"].sum()),
                "retained_cluster_size_distribution": ", ".join(
                    str(size) for size in retained_details["n_assets"].tolist()
                ),
                "retained_average_stability_distribution": ", ".join(
                    f"{value:.3f}"
                    for value in retained_details["average_internal_stability"].tolist()
                ),
            }
        )

    return TauConsensusDiagnostics(
        tau_diagnostics=pd.DataFrame(diagnostic_rows),
        tau_consensus_clusters=tau_consensus_clusters,
        tau_consensus_linkages=tau_consensus_linkages,
        tau_consensus_distances=tau_consensus_distances,
        tau_cluster_details=tau_cluster_details,
    )


def select_tau_consensus_clusters(
    diagnostics: TauConsensusDiagnostics,
    *,
    selected_tau: float,
) -> SelectedTauConsensusClusters:
    """Select one tau from precomputed diagnostics and build retained clusters."""
    selected_tau = float(selected_tau)
    if selected_tau not in diagnostics.tau_consensus_clusters:
        raise ValueError("selected_tau must be one of the diagnostic tau values.")

    selected_clusters = diagnostics.tau_consensus_clusters[selected_tau]
    selected_details = diagnostics.tau_cluster_details[selected_tau]
    retained_cluster_ids = selected_details.loc[
        selected_details["retained_for_downstream_models"],
        "cluster",
    ].tolist()
    retained_labels = selected_clusters.labels.loc[
        selected_clusters.labels.isin(retained_cluster_ids)
    ].sort_values(kind="stable")
    retained_clusters = ClusterResult(
        labels=retained_labels,
        sort_order=tuple(retained_labels.index.tolist()),
        distribution=tuple(
            int((retained_labels == cluster_id).sum())
            for cluster_id in retained_cluster_ids
        ),
    )

    return SelectedTauConsensusClusters(
        selected_tau=selected_tau,
        selected_consensus_clusters=selected_clusters,
        selected_consensus_linkage=diagnostics.tau_consensus_linkages[selected_tau],
        selected_consensus_distance=diagnostics.tau_consensus_distances[selected_tau],
        selected_cluster_details=selected_details,
        retained_cluster_ids=retained_cluster_ids,
        retained_clusters=retained_clusters,
    )
