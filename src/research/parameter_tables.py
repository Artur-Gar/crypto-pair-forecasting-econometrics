from __future__ import annotations

from collections.abc import Sequence
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from tqdm.auto import tqdm

from core.config import BenchmarkConfig, FactorModelConfig, VECMConfig
from core.types import ClusterResult, MarketDataBundle, Pair, normalize_pair, pair_key, unique_assets
from models.dfm_kalman import fit_kalman_state
from models.dfm_pca import (
    block_coefficients_and_residuals,
    global_coefficients_and_residuals,
    standardize_frame,
)
from models.vecm import RollingVECMForecaster


def significance_stars(p_value: float | None) -> str:
    if p_value is None or not np.isfinite(p_value):
        return ""
    if p_value <= 0.01:
        return "***"
    if p_value <= 0.05:
        return "**"
    if p_value <= 0.10:
        return "*"
    return ""


def _pvalue_with_stars(p_value: float | None) -> str:
    if p_value is None or not np.isfinite(p_value):
        return ""
    return f"{p_value:.3f}{significance_stars(p_value)}"


def _tail_frame(frame: pd.DataFrame, window: int | None) -> pd.DataFrame:
    if window is None:
        return frame.dropna()
    return frame.dropna().iloc[-window:]


def _coefficient_row(
    *,
    model: str,
    coefficient: float,
    p_value: float | None,
    **fields: object,
) -> dict[str, object]:
    return {
        "model": model,
        **fields,
        "coefficient": float(coefficient),
        "p_value": p_value,
        "significance": significance_stars(p_value),
        "p_value_with_stars": _pvalue_with_stars(p_value),
    }


def estimate_var_parameters(
    data: MarketDataBundle,
    *,
    pairs: Sequence[Pair],
    config: BenchmarkConfig,
    rolling_window: int | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for pair in tqdm([normalize_pair(pair) for pair in pairs], desc="VAR parameter tables", leave=False):
        pair_returns = _tail_frame(data.returns.loc[:, list(pair)], rolling_window)
        if len(pair_returns) <= 2:
            continue
        model = VAR(pair_returns)
        maxlags = max(1, min(config.var_maxlags, len(pair_returns) - 1))
        minlags = min(max(1, config.var_minlags), maxlags)
        fitted = model.fit(maxlags=maxlags, ic="aic")
        selected_lag = max(int(fitted.k_ar), minlags)
        if selected_lag != int(fitted.k_ar):
            fitted = model.fit(selected_lag)

        params = fitted.params
        pvalues = fitted.pvalues
        for term in params.index:
            for equation in params.columns:
                coefficient = float(params.loc[term, equation])
                p_value = float(pvalues.loc[term, equation])
                lag = None
                predictor = str(term)
                term_type = "constant" if term == "const" else "lag"
                if str(term).startswith("L") and "." in str(term):
                    lag_text, predictor = str(term).split(".", 1)
                    lag = int(lag_text[1:])
                rows.append(
                    _coefficient_row(
                        model="VAR",
                        pair=pair_key(pair),
                        asset_1=pair[0],
                        asset_2=pair[1],
                        equation=str(equation),
                        term=str(term),
                        term_type=term_type,
                        lag=lag,
                        predictor=predictor,
                        selected_lag=selected_lag,
                        coefficient=coefficient,
                        p_value=p_value,
                    )
                )
    return pd.DataFrame(rows)


def estimate_arima_parameters(
    data: MarketDataBundle,
    *,
    assets: Sequence[str],
    config: BenchmarkConfig,
    rolling_window: int | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    candidate_orders = [
        (p, config.arima_d, q)
        for p in range(1, config.arima_max_p + 1)
        for q in range(0, config.arima_max_q + 1)
    ]

    for asset in tqdm(list(assets), desc="ARIMA parameter tables", leave=False):
        train_series = _tail_frame(data.returns.loc[:, [asset]], rolling_window).iloc[:, 0]
        best_fit = None
        best_order = candidate_orders[0]
        best_aic = float("inf")
        for order in candidate_orders:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ARIMA(train_series, order=order).fit()
            except Exception:
                continue
            if fit.aic < best_aic:
                best_fit = fit
                best_order = order
                best_aic = float(fit.aic)
        if best_fit is None:
            continue

        for term, coefficient in best_fit.params.items():
            if term == "sigma2":
                continue
            p_value = float(best_fit.pvalues.loc[term])
            term_text = str(term)
            term_type = "other"
            lag = None
            if term_text.startswith("ar.L"):
                term_type = "AR"
                lag = int(term_text.split("L", 1)[1])
            elif term_text.startswith("ma.L"):
                term_type = "MA"
                lag = int(term_text.split("L", 1)[1])
            elif term_text in {"const", "intercept"}:
                term_type = "constant"
            rows.append(
                _coefficient_row(
                    model="ARIMA",
                    asset=str(asset),
                    term=term_text,
                    term_type=term_type,
                    lag=lag,
                    selected_order=str(best_order),
                    aic=best_aic,
                    coefficient=float(coefficient),
                    p_value=p_value,
                )
            )
    return pd.DataFrame(rows)


def estimate_vecm_parameters(
    data: MarketDataBundle,
    *,
    pairs: Sequence[Pair],
    config: VECMConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    forecaster = RollingVECMForecaster(config)
    for pair in tqdm([normalize_pair(pair) for pair in pairs], desc="VECM parameter tables", leave=False):
        train_pair = _tail_frame(data.log_open.loc[:, list(pair)], config.rolling_window)
        if len(train_pair) <= config.maxlags + 2:
            continue
        fitted = forecaster._fit_pair(train_pair)
        names = list(fitted.names)
        pair_id = pair_key(pair)

        for equation_index, equation in enumerate(names):
            for rank_index in range(fitted.alpha.shape[1]):
                p_value = float(fitted.pvalues_alpha[equation_index, rank_index])
                rows.append(
                    _coefficient_row(
                        model="VECM",
                        pair=pair_id,
                        asset_1=pair[0],
                        asset_2=pair[1],
                        equation=equation,
                        term=f"alpha {rank_index + 1}",
                        term_type="alpha",
                        selected_lag=int(fitted.k_ar),
                        coefficient=float(fitted.alpha[equation_index, rank_index]),
                        p_value=p_value,
                    )
                )

        beta_pvalues = getattr(fitted, "pvalues_beta", np.full_like(fitted.beta, np.nan, dtype=float))
        for asset_index, asset in enumerate(names):
            for rank_index in range(fitted.beta.shape[1]):
                p_value = float(beta_pvalues[asset_index, rank_index])
                rows.append(
                    _coefficient_row(
                        model="VECM",
                        pair=pair_id,
                        asset_1=pair[0],
                        asset_2=pair[1],
                        equation="cointegration",
                        term=f"beta {rank_index + 1} {asset}",
                        term_type="beta",
                        selected_lag=int(fitted.k_ar),
                        coefficient=float(fitted.beta[asset_index, rank_index]),
                        p_value=p_value,
                    )
                )

        n_assets = len(names)
        for equation_index, equation in enumerate(names):
            for column_index in range(fitted.gamma.shape[1]):
                lag = column_index // n_assets + 1
                predictor = names[column_index % n_assets]
                p_value = float(fitted.pvalues_gamma[equation_index, column_index])
                rows.append(
                    _coefficient_row(
                        model="VECM",
                        pair=pair_id,
                        asset_1=pair[0],
                        asset_2=pair[1],
                        equation=equation,
                        term=f"lag {lag} {predictor}",
                        term_type="gamma",
                        lag=lag,
                        predictor=predictor,
                        selected_lag=int(fitted.k_ar),
                        coefficient=float(fitted.gamma[equation_index, column_index]),
                        p_value=p_value,
                    )
                )
    return pd.DataFrame(rows)


def _asset_cluster_map(clusters: ClusterResult) -> dict[str, int]:
    return {str(asset): int(cluster_id) for asset, cluster_id in clusters.labels.items()}


def _dfm_loading_rows(
    *,
    method: str,
    assets: Sequence[str],
    clusters: ClusterResult,
    global_coefficients: np.ndarray,
    global_pvalues: np.ndarray,
    block_coefficients: np.ndarray,
    block_pvalues: np.ndarray,
    num_global_factors: int,
    num_block_factors: int,
) -> list[dict[str, object]]:
    cluster_by_asset = _asset_cluster_map(clusters)
    rows: list[dict[str, object]] = []
    distribution = clusters.distribution
    cluster_ids = list(pd.Series(clusters.labels).loc[list(assets)].drop_duplicates().tolist())

    for asset_index, asset in enumerate(assets):
        cluster = cluster_by_asset[str(asset)]
        for factor_index in range(num_global_factors):
            rows.append(
                _coefficient_row(
                    model="DFM",
                    method=method,
                    asset=str(asset),
                    cluster=cluster,
                    factor_type="global",
                    factor_number=factor_index + 1,
                    coefficient=float(global_coefficients[asset_index, factor_index]),
                    p_value=float(global_pvalues[asset_index, factor_index]),
                )
            )

    row_offset = 0
    column_offset = 0
    for block_position, block_size in enumerate(distribution):
        cluster = int(cluster_ids[block_position]) if block_position < len(cluster_ids) else block_position + 1
        for local_index in range(block_size):
            asset_index = row_offset + local_index
            asset = str(assets[asset_index])
            for factor_index in range(num_block_factors):
                column = column_offset + factor_index
                rows.append(
                    _coefficient_row(
                        model="DFM",
                        method=method,
                        asset=asset,
                        cluster=cluster,
                        factor_type="block",
                        factor_number=factor_index + 1,
                        coefficient=float(block_coefficients[asset_index, column]),
                        p_value=float(block_pvalues[asset_index, column]),
                    )
                )
        row_offset += block_size
        column_offset += num_block_factors
    return rows


def estimate_dfm_factor_parameters(
    data: MarketDataBundle,
    *,
    clusters: ClusterResult,
    config: FactorModelConfig,
    include_kalman: bool = True,
) -> pd.DataFrame:
    ordered_assets = list(clusters.sort_order)
    ordered_returns = data.returns.loc[:, ordered_assets]
    normalized_returns = standardize_frame(ordered_returns)

    pca_global, pca_global_residuals, _, pca_global_pvalues = global_coefficients_and_residuals(
        normalized_returns,
        num_components=config.num_global_factors,
        method="pca",
    )
    pca_block, _, _, pca_block_pvalues = block_coefficients_and_residuals(
        pca_global_residuals,
        distribution=clusters.distribution,
        num_global_factors=config.num_global_factors,
        num_block_factors=config.num_block_factors,
        method="pca",
    )
    rows = _dfm_loading_rows(
        method="PCA",
        assets=ordered_assets,
        clusters=clusters,
        global_coefficients=pca_global,
        global_pvalues=pca_global_pvalues,
        block_coefficients=pca_block,
        block_pvalues=pca_block_pvalues,
        num_global_factors=config.num_global_factors,
        num_block_factors=config.num_block_factors,
    )

    if include_kalman:
        kalman_state = fit_kalman_state(
            ordered_returns,
            distribution=clusters.distribution,
            factor_config=config,
        )
        kf_global, kf_global_residuals, _, kf_global_pvalues = global_coefficients_and_residuals(
            normalized_returns,
            num_components=config.num_global_factors,
            method="kalman",
            component_state=kalman_state.factors,
        )
        kf_block, _, _, kf_block_pvalues = block_coefficients_and_residuals(
            kf_global_residuals,
            distribution=clusters.distribution,
            num_global_factors=config.num_global_factors,
            num_block_factors=config.num_block_factors,
            method="kalman",
            component_state=kalman_state.factors,
        )
        rows.extend(
            _dfm_loading_rows(
                method="Kalman",
                assets=ordered_assets,
                clusters=clusters,
                global_coefficients=kf_global,
                global_pvalues=kf_global_pvalues,
                block_coefficients=kf_block,
                block_pvalues=kf_block_pvalues,
                num_global_factors=config.num_global_factors,
                num_block_factors=config.num_block_factors,
            )
        )

    return pd.DataFrame(rows)


def selected_pair_assets(pairs: Sequence[Pair]) -> list[str]:
    return unique_assets(tuple(normalize_pair(pair) for pair in pairs))
