from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import statsmodels.api as sm

from core.config import FactorModelConfig
from core.types import ClusterResult, MarketDataBundle


@dataclass(frozen=True)
class DFMState:
    ordered_assets: tuple[str, ...]
    distribution: tuple[int, ...]
    num_global_factors: int
    num_block_factors: int
    mean: pd.Series
    std: pd.Series
    H: np.ndarray
    F: np.ndarray
    factors: pd.DataFrame


def standardize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean(axis=0)) / frame.std(axis=0)


def pca_factors(frame: pd.DataFrame, num_components: int) -> np.ndarray:
    covariance = (frame.T @ frame) / frame.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    ordering = np.argsort(eigenvalues)[::-1]
    principal_vectors = eigenvectors[:, ordering[:num_components]]
    return frame.to_numpy() @ principal_vectors


def global_coefficients_and_residuals(
    normalized_returns: pd.DataFrame,
    *,
    num_components: int,
    method: str,
    component_state: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    if method == "pca":
        global_component = pca_factors(normalized_returns, num_components)
    elif component_state is not None:
        global_component = component_state.iloc[:, :num_components].to_numpy()
    else:
        raise ValueError("component_state is required for Kalman-based refits.")

    coefficients: list[np.ndarray] = []
    pvalues: list[np.ndarray] = []
    residuals: dict[str, pd.Series] = {}

    for asset in normalized_returns.columns:
        results = sm.OLS(normalized_returns.loc[:, asset], global_component).fit()
        coefficients.append(np.asarray(results.params, dtype=float))
        current_pvalues = np.asarray(results.pvalues, dtype=float)
        pvalues.append(current_pvalues)
        residuals[asset] = results.resid

    return (
        np.vstack(coefficients),
        pd.DataFrame(residuals, index=normalized_returns.index),
        global_component,
        np.vstack(pvalues),
    )


def block_coefficients_and_residuals(
    global_residuals: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
    method: str,
    component_state: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    if method == "kalman":
        if component_state is None:
            raise ValueError("component_state is required for Kalman-based refits.")
        start = num_global_factors
        stop = start + len(distribution) * num_block_factors
        block_component = component_state.iloc[:, start:stop].to_numpy()
    else:
        block_components: list[np.ndarray] = []
        start = 0
        for block_size in distribution:
            block = global_residuals.iloc[:, start : start + block_size]
            block_components.append(pca_factors(block, num_block_factors))
            start += block_size
        block_component = np.hstack(block_components)

    n_assets = global_residuals.shape[1]
    coefficient_matrix = np.zeros((n_assets, len(distribution) * num_block_factors), dtype=float)
    pvalue_matrix = np.ones_like(coefficient_matrix)
    idiosyncratic_residuals: dict[str, pd.Series] = {}

    row_offset = 0
    column_offset = 0
    for block_size in distribution:
        current_assets = global_residuals.columns[row_offset : row_offset + block_size]
        current_component = block_component[:, column_offset : column_offset + num_block_factors]
        for local_index, asset in enumerate(current_assets):
            results = sm.OLS(global_residuals.loc[:, asset], current_component).fit()
            params = np.asarray(results.params, dtype=float)
            pvalues = np.asarray(results.pvalues, dtype=float)
            coefficient_matrix[row_offset + local_index, column_offset : column_offset + num_block_factors] = params
            pvalue_matrix[row_offset + local_index, column_offset : column_offset + num_block_factors] = pvalues
            idiosyncratic_residuals[asset] = results.resid
        row_offset += block_size
        column_offset += num_block_factors

    return (
        coefficient_matrix,
        pd.DataFrame(idiosyncratic_residuals, index=global_residuals.index),
        block_component,
        pvalue_matrix,
    )


def build_loading_matrix(
    global_coefficients: np.ndarray,
    block_coefficients: np.ndarray,
) -> np.ndarray:
    n_assets = global_coefficients.shape[0]
    return np.concatenate((global_coefficients, block_coefficients, np.eye(n_assets)), axis=1)


def combine_factors(
    global_component: np.ndarray,
    block_component: np.ndarray,
    idiosyncratic_residuals: pd.DataFrame,
    *,
    index: pd.Index,
) -> pd.DataFrame:
    return pd.DataFrame(
        np.concatenate((global_component, block_component, idiosyncratic_residuals.to_numpy()), axis=1),
        index=index,
    )


def fit_factor_transition(
    factors: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    coefficients: list[float] = []
    variances: list[float] = []
    residuals: dict[int, pd.Series] = {}

    for factor_idx, column in enumerate(factors.columns):
        factor = factors.loc[:, column].astype(float)
        y = factor.iloc[1:].to_numpy(dtype=float)
        x = factor.iloc[:-1].to_numpy(dtype=float).reshape(-1, 1)
        results = sm.OLS(y, x).fit()

        coefficient = float(results.params[0])
        coefficients.append(coefficient)
        variances.append(float(results.mse_resid))
        residuals[factor_idx] = pd.Series(results.resid, index=factor.index[1:])

    return np.diag(coefficients), pd.DataFrame(residuals, index=factors.index[1:]), np.array(variances, dtype=float)


def fit_pca_state(
    ordered_returns: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> DFMState:
    mean = ordered_returns.mean(axis=0)
    std = ordered_returns.std(axis=0)
    normalized_returns = (ordered_returns - mean) / std
    global_coefficients, global_residuals, global_component, _ = global_coefficients_and_residuals(
        normalized_returns,
        num_components=factor_config.num_global_factors,
        method="pca",
    )
    block_coefficients, idiosyncratic_residuals, block_component, _ = block_coefficients_and_residuals(
        global_residuals,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
        method="pca",
    )
    factors = combine_factors(
        global_component,
        block_component,
        idiosyncratic_residuals,
        index=normalized_returns.index,
    )
    H = build_loading_matrix(
        global_coefficients,
        block_coefficients,
    )
    F, _, _ = fit_factor_transition(factors)
    return DFMState(
        ordered_assets=tuple(ordered_returns.columns.tolist()),
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
        mean=mean,
        std=std,
        H=H,
        F=F,
        factors=factors,
    )


def forecast_from_state(state: DFMState) -> pd.Series:
    normalized_prediction = state.H @ state.F @ state.factors.iloc[-1].to_numpy(dtype=float)
    prediction = normalized_prediction * state.std.to_numpy(dtype=float) + state.mean.to_numpy(dtype=float)
    return pd.Series(prediction, index=list(state.ordered_assets), dtype=float)


@dataclass
class DFMPCAForecaster:
    factor_config: FactorModelConfig

    def generate_asset_forecasts(
        self,
        data: MarketDataBundle,
        *,
        clusters: ClusterResult,
        start_position: int,
        end_position: int,
    ) -> pd.DataFrame:
        ordered_assets = list(clusters.sort_order)
        ordered_returns = data.returns.loc[:, ordered_assets]
        decision_index = data.price_index[start_position:end_position]
        forecasts = pd.DataFrame(index=decision_index, columns=ordered_assets, dtype=float)

        decision_positions = enumerate(decision_index, start=start_position)
        for decision_position, decision_date in tqdm(
            decision_positions,
            total=len(decision_index),
            desc="DFM PCA forecasts",
            leave=False,
        ):
            train_returns = ordered_returns.iloc[:decision_position]
            state = fit_pca_state(
                train_returns,
                distribution=clusters.distribution,
                factor_config=self.factor_config,
            )
            forecasts.loc[decision_date, ordered_assets] = forecast_from_state(state)
        return forecasts
