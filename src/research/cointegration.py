from __future__ import annotations

from itertools import combinations

import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from core.config import ExecutionConfig
from core.types import ClusterResult, Pair, PairSelectionResult
from core.parallel import map_in_threads


def build_adf_stationarity_table(series_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize ADF statistics and stationarity levels for each series."""
    rows: list[dict[str, object]] = []
    for asset in series_frame.columns:
        result = adfuller(series_frame.loc[:, asset])
        pvalue = float(result[1])
        rows.append(
            {
                "asset": asset,
                "test_statistic": float(result[0]),
                "critical_value_95": float(result[4]["5%"]),
                "p_value": pvalue,
                "stationary": bool(result[0] < result[4]["5%"]),
                "significance_level": (
                    "1%"
                    if pvalue <= 0.01
                    else "5%"
                    if pvalue <= 0.05
                    else "10%"
                    if pvalue <= 0.10
                    else None
                ),
            }
        )
    return pd.DataFrame(rows).set_index("asset")


def johansen_screen(
    log_prices: pd.DataFrame,
    clusters: ClusterResult,
    *,
    train_end_position: int,
    maxlags: int = 5,
    det_order: int = 0,
    execution: ExecutionConfig | None = None,
) -> pd.DataFrame:
    """
    Run pairwise Johansen screening inside each cluster on a train slice.

    `train_end_position` is inclusive on the log-price panel.
    """
    if train_end_position >= len(log_prices):
        raise ValueError("train_end_position exceeds the available sample.")

    train_slice = log_prices.iloc[: train_end_position + 1]
    screening_tasks: list[tuple[int, Pair]] = []
    for cluster_id in sorted(clusters.labels.unique().tolist()):
        assets = clusters.assets_in_cluster(cluster_id)
        screening_tasks.extend((int(cluster_id), normalize_pair(pair)) for pair in combinations(assets, 2))

    def screen_pair(task: tuple[int, Pair]) -> dict[str, object]:
        cluster_id, pair = task
        pair_frame = train_slice.loc[:, list(pair)].reset_index(drop=True)
        var_model = VAR(pair_frame)
        var_fit = var_model.fit(maxlags=maxlags, ic="aic")
        optimal_lag = max(int(var_fit.k_ar), 1)
        johansen = coint_johansen(pair_frame, det_order=det_order, k_ar_diff=optimal_lag)
        test_statistic = float(johansen.lr1[0])
        critical_value_99 = float(johansen.cvt[0, 2]) # NOTE [0, 1] would be for 95% critical value 
        return {
            "cluster": cluster_id,
            "pair": pair,
            "pair_key": pair_key(pair),
            "test_statistic": round(test_statistic, 6),
            "critical_value_99": round(critical_value_99, 6),
            "cointegrated": bool(test_statistic > critical_value_99),
            "var_lag": optimal_lag,
        }

    rows = map_in_threads(screening_tasks, screen_pair, execution=execution)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["cluster", "test_statistic"], ascending=[True, False]).reset_index(drop=True)


def select_top_pairs_per_cluster(
    johansen_table: pd.DataFrame,
    *,
    max_pairs_per_cluster: int | None,
    max_pairs_per_asset: int | None = None,
) -> PairSelectionResult:
    """Keep strongest cointegrated pairs, optionally limiting cluster and asset reuse."""
    if johansen_table.empty:
        return PairSelectionResult(table=johansen_table.copy(), pairs=tuple())
    if max_pairs_per_asset is not None and max_pairs_per_asset < 1:
        raise ValueError("max_pairs_per_asset must be positive or None.")
    if max_pairs_per_cluster is not None and max_pairs_per_cluster < 1:
        raise ValueError("max_pairs_per_cluster must be positive or None.")

    candidates = johansen_table.loc[johansen_table["cointegrated"]].copy()
    if candidates.empty:
        return PairSelectionResult(table=candidates.reset_index(drop=True), pairs=tuple())

    critical_columns = [column for column in candidates.columns if column.startswith("critical_value_")]
    if critical_columns:
        candidates["test_margin"] = candidates["test_statistic"] - candidates[critical_columns[0]]
        sort_columns = ["test_margin", "test_statistic"]
    else:
        sort_columns = ["test_statistic"]
    candidates = candidates.sort_values(sort_columns, ascending=[False] * len(sort_columns))

    selected_rows: list[pd.Series] = []
    cluster_counts: dict[int, int] = {}
    asset_counts: dict[str, int] = {}
    for _, row in candidates.iterrows():
        cluster_id = int(row["cluster"])
        if max_pairs_per_cluster is not None and cluster_counts.get(cluster_id, 0) >= max_pairs_per_cluster:
            continue

        pair = normalize_pair(row["pair"])
        if max_pairs_per_asset is not None and any(
            asset_counts.get(asset, 0) >= max_pairs_per_asset for asset in pair
        ):
            continue

        selected_rows.append(row)
        cluster_counts[cluster_id] = cluster_counts.get(cluster_id, 0) + 1
        for asset in pair:
            asset_counts[asset] = asset_counts.get(asset, 0) + 1

    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    pairs = tuple(tuple(pair) for pair in selected["pair"].tolist())
    return PairSelectionResult(table=selected, pairs=pairs)  # type: ignore[arg-type]


def normalize_pair(pair: Pair | tuple[str, str]) -> Pair:
    return (str(pair[0]), str(pair[1]))


def pair_key(pair: Pair) -> str:
    return f"{pair[0]}__{pair[1]}"

