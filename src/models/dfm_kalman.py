from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from filterpy.kalman import KalmanFilter
from scipy.linalg import block_diag

from core.config import FactorModelConfig
from models.dfm_pca import (
    build_loading_matrix,
    block_coefficients_and_residuals,
    combine_factors,
    fit_factor_transition,
    forecast_from_state,
    global_coefficients_and_residuals,
    standardize_frame,
)
from core.types import ClusterResult, MarketDataBundle


# Small ridge used only for numerical stability of state covariance matrices.
KALMAN_COVARIANCE_RIDGE = 1e-6


@dataclass(frozen=True)
class KalmanDFMState:
    ordered_assets: tuple[str, ...]
    distribution: tuple[int, ...]
    num_global_factors: int
    num_block_factors: int
    mean: pd.Series
    std: pd.Series
    H: np.ndarray
    F: np.ndarray
    factors: pd.DataFrame
    Q: np.ndarray
    P: np.ndarray


def _state_covariance_matrix(
    factors: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
) -> np.ndarray:
    common_count = num_global_factors + len(distribution) * num_block_factors
    variances = np.diag(factors.var(ddof=1).to_numpy())
    idiosyncratic_covariance = factors.cov().to_numpy()[common_count:, common_count:]
    if idiosyncratic_covariance.size == 0:
        return variances[:common_count, :common_count]
    return block_diag(variances[:common_count, :common_count], idiosyncratic_covariance)


def _process_covariance(residuals: pd.DataFrame) -> np.ndarray:
    covariance = np.cov(residuals.to_numpy(), rowvar=False)
    covariance = np.atleast_2d(covariance)
    return covariance


def _regularize_covariance(
    covariance: np.ndarray,
    *,
    ridge: float = KALMAN_COVARIANCE_RIDGE,
) -> np.ndarray:
    """Add a tiny ridge to keep state covariance matrices invertible."""
    covariance = np.asarray(covariance, dtype=float)
    covariance = np.nan_to_num(covariance, nan=0.0, posinf=0.0, neginf=0.0)
    covariance = np.atleast_2d(covariance)
    covariance = (covariance + covariance.T) / 2.0
    diagonal = np.diag(covariance)
    scale = float(np.mean(np.abs(diagonal))) if diagonal.size else 1.0
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return covariance + np.eye(covariance.shape[0]) * ridge * scale


def _measurement_noise_covariance(
    normalized_returns: pd.DataFrame,
    *,
    component_state: pd.DataFrame,
    loading_matrix: np.ndarray,
    measurement_noise_scale: float,
) -> np.ndarray:
    """Build R for Y_t = H f_t + v_t.

    The idiosyncratic state factors still capture asset-specific dynamics.
    R only allows a small amount of one-period observation/model noise so that
    the Kalman smoother does not force latent factors to match every noisy
    crypto return exactly. Setting measurement_noise_scale=0.0 gives R=0.
    """
    n_assets = normalized_returns.shape[1]
    if measurement_noise_scale <= 0.0:
        return np.zeros((n_assets, n_assets))

    fitted = component_state.to_numpy(dtype=float) @ loading_matrix.T
    residuals = normalized_returns.to_numpy(dtype=float) - fitted
    variances = np.var(residuals, axis=0, ddof=1)
    fallback_variances = normalized_returns.var(axis=0, ddof=1).to_numpy(dtype=float)
    variances = np.where(np.isfinite(variances) & (variances > 0.0), variances, fallback_variances)
    variances = np.where(np.isfinite(variances) & (variances > 0.0), variances, 1.0)
    return np.diag(variances * measurement_noise_scale)


def _common_factor_count(
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
) -> int:
    return num_global_factors + len(distribution) * num_block_factors


def _normalize_common_factors(
    component_state: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
) -> pd.DataFrame:
    """Fix factor scale identification for global and block factors."""
    normalized = component_state.copy()
    common_count = _common_factor_count(
        distribution=distribution,
        num_global_factors=num_global_factors,
        num_block_factors=num_block_factors,
    )
    if common_count == 0:
        return normalized

    common = normalized.iloc[:, :common_count]
    std = common.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)
    mean = common.mean(axis=0)
    normalized.iloc[:, :common_count] = (common - mean) / std
    return normalized


def _initial_component_state(
    normalized_returns: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> pd.DataFrame:
    _, global_residuals, global_component, _ = global_coefficients_and_residuals(
        normalized_returns,
        num_components=factor_config.num_global_factors,
        method="pca",
    )
    _, idiosyncratic_residuals, block_component, _ = block_coefficients_and_residuals(
        global_residuals,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
        method="pca",
    )
    return combine_factors(
        global_component,
        block_component,
        idiosyncratic_residuals,
        index=normalized_returns.index,
    )


def _estimate_kalman_parameters(
    normalized_returns: pd.DataFrame,
    component_state: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global_coefficients, global_residuals, _, _ = global_coefficients_and_residuals(
        normalized_returns,
        num_components=factor_config.num_global_factors,
        method="kalman",
        component_state=component_state,
    )
    block_coefficients, _, _, _ = block_coefficients_and_residuals(
        global_residuals,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
        method="kalman",
        component_state=component_state,
    )
    H = build_loading_matrix(global_coefficients, block_coefficients)
    F, ar_residuals, ar_variances = fit_factor_transition(component_state)
    Q = _regularize_covariance(_process_covariance(ar_residuals))
    P = _regularize_covariance(
        _state_covariance_matrix(
            component_state,
            distribution=distribution,
            num_global_factors=factor_config.num_global_factors,
            num_block_factors=factor_config.num_block_factors,
        )
    )
    return H, F, Q, P, ar_variances


def _run_kalman_iteration(
    normalized_returns: pd.DataFrame,
    *,
    component_state: pd.DataFrame | None,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if component_state is None:
        component_state = _initial_component_state(
            normalized_returns,
            distribution=distribution,
            factor_config=factor_config,
        )

    component_state = _normalize_common_factors(
        component_state,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
    )
    H, F, Q, P, ar_variances = _estimate_kalman_parameters(
        normalized_returns,
        component_state,
        distribution=distribution,
        factor_config=factor_config,
    )

    n_factors = component_state.shape[1]
    n_assets = normalized_returns.shape[1]
    # Kalman DFM observation equation: Y_t = H f_t + v_t.
    # The idiosyncratic state factors model asset-specific dynamics; v_t is a
    # small diagonal measurement/model-noise term controlled explicitly by
    # factor_config.measurement_noise_scale.
    measurement_noise = _measurement_noise_covariance(
        normalized_returns,
        component_state=component_state,
        loading_matrix=H,
        measurement_noise_scale=factor_config.measurement_noise_scale,
    )
    kalman = KalmanFilter(dim_x=n_factors, dim_z=n_assets)
    kalman.x = component_state.iloc[0].to_numpy(dtype=float)
    kalman.F = F
    kalman.H = H
    kalman.P = P
    kalman.Q = Q
    kalman.R = measurement_noise

    observations = normalized_returns.to_numpy(dtype=float)
    n_periods = len(observations)
    transition_matrices = [F] * n_periods
    process_covariances = [Q] * n_periods
    measurement_matrices = [H] * n_periods
    measurement_covariances = [kalman.R] * n_periods
    mu, cov, _, _ = kalman.batch_filter(
        observations,
        Fs=transition_matrices,
        Qs=process_covariances,
        Hs=measurement_matrices,
        Rs=measurement_covariances,
    )
    smoother_q = Q if factor_config.use_full_process_covariance else _regularize_covariance(np.diag(ar_variances))
    xs, _, _, _ = kalman.rts_smoother(
        mu,
        cov,
        Fs=transition_matrices,
        Qs=[smoother_q] * n_periods,
    )
    updated_components = pd.DataFrame(xs, index=normalized_returns.index)
    updated_components = _normalize_common_factors(
        updated_components,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
    )
    H, F, Q, P, _ = _estimate_kalman_parameters(
        normalized_returns,
        updated_components,
        distribution=distribution,
        factor_config=factor_config,
    )
    return updated_components, H, F, Q, P


def _extend_component_state_to_index(
    component_state: pd.DataFrame,
    target_index: pd.Index,
    transition_matrix: np.ndarray,
) -> pd.DataFrame:
    if len(component_state) == len(target_index):
        extended = component_state.copy()
        extended.index = target_index
        return extended
    if len(component_state) > len(target_index):
        extended = component_state.iloc[: len(target_index)].copy()
        extended.index = target_index
        return extended

    extended = component_state.copy()
    for next_position in range(len(extended), len(target_index)):
        next_factor = transition_matrix @ extended.iloc[-1].to_numpy(dtype=float)
        extended.loc[target_index[next_position]] = next_factor
    return extended


def _common_factor_metadata(
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
) -> list[dict[str, object]]:
    factors: list[dict[str, object]] = []
    for factor_number in range(1, num_global_factors + 1):
        factors.append(
            {
                "factor_index": len(factors),
                "factor": f"global_{factor_number}",
                "factor_type": "global",
                "block_position": None,
            }
        )
    for block_position, _ in enumerate(distribution, start=1):
        for factor_number in range(1, num_block_factors + 1):
            suffix = str(block_position) if num_block_factors == 1 else f"{block_position}_{factor_number}"
            factors.append(
                {
                    "factor_index": len(factors),
                    "factor": f"block_{suffix}",
                    "factor_type": "block",
                    "block_position": block_position,
                }
            )
    return factors


def _asset_block_positions(distribution: tuple[int, ...]) -> list[int]:
    block_positions: list[int] = []
    for block_position, block_size in enumerate(distribution, start=1):
        block_positions.extend([block_position] * block_size)
    return block_positions


def _all_factor_metadata(
    assets: list[str],
    *,
    distribution: tuple[int, ...],
    num_global_factors: int,
    num_block_factors: int,
) -> list[dict[str, object]]:
    factors = _common_factor_metadata(
        distribution=distribution,
        num_global_factors=num_global_factors,
        num_block_factors=num_block_factors,
    )
    for asset in assets:
        factors.append(
            {
                "factor_index": len(factors),
                "factor": f"{asset}_idiosyn",
                "factor_type": "idiosyncratic",
                "block_position": None,
                "asset": asset,
            }
        )
    return factors


def kalman_coefficient_convergence(
    ordered_returns: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mean = ordered_returns.mean(axis=0)
    std = ordered_returns.std(axis=0)
    normalized_returns = (ordered_returns - mean) / std
    component_state: pd.DataFrame | None = None
    assets = [str(asset) for asset in ordered_returns.columns]
    common_factor_metadata = _common_factor_metadata(
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
    )
    all_factor_metadata = _all_factor_metadata(
        assets,
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
    )
    asset_blocks = _asset_block_positions(distribution)
    common_count = len(common_factor_metadata)
    ar_rows: list[dict[str, object]] = []
    loading_rows: list[dict[str, object]] = []

    for iteration in tqdm(
        range(1, factor_config.kalman_fit_iterations + 1),
        total=factor_config.kalman_fit_iterations,
        desc="Kalman coefficient convergence",
        leave=False,
    ):
        component_state, H, F, _, _ = _run_kalman_iteration(
            normalized_returns,
            component_state=component_state,
            distribution=distribution,
            factor_config=factor_config,
        )
        for factor_info in all_factor_metadata:
            factor_index = int(factor_info["factor_index"])
            ar_rows.append(
                {
                    "iteration": iteration,
                    "factor": factor_info["factor"],
                    "factor_type": factor_info["factor_type"],
                    "asset": factor_info.get("asset"),
                    "coefficient": float(F[factor_index, factor_index]),
                }
            )

        for asset_index, asset in enumerate(normalized_returns.columns):
            asset = str(asset)
            asset_block = asset_blocks[asset_index]
            for factor_info in common_factor_metadata:
                factor_type = str(factor_info["factor_type"])
                if factor_type == "block" and factor_info["block_position"] != asset_block:
                    continue
                factor_index = int(factor_info["factor_index"])
                loading_rows.append(
                    {
                        "iteration": iteration,
                        "asset": asset,
                        "factor": factor_info["factor"],
                        "factor_type": factor_type,
                        "coefficient": float(H[asset_index, factor_index]),
                    }
                )
            loading_rows.append(
                {
                    "iteration": iteration,
                    "asset": asset,
                    "factor": f"{asset}_idiosyn",
                    "factor_type": "idiosyncratic",
                    "coefficient": float(H[asset_index, common_count + asset_index]),
                }
            )

    return pd.DataFrame(ar_rows), pd.DataFrame(loading_rows)


def fit_kalman_state(
    ordered_returns: pd.DataFrame,
    *,
    distribution: tuple[int, ...],
    factor_config: FactorModelConfig,
) -> KalmanDFMState:
    mean = ordered_returns.mean(axis=0)
    std = ordered_returns.std(axis=0)
    normalized_returns = (ordered_returns - mean) / std
    component_state: pd.DataFrame | None = None
    H = F = Q = P = None
    for _ in tqdm(
        range(factor_config.kalman_fit_iterations),
        total=factor_config.kalman_fit_iterations,
        desc="Kalman factor fit",
        leave=False,
    ):
        component_state, H, F, Q, P = _run_kalman_iteration(
            normalized_returns,
            component_state=component_state,
            distribution=distribution,
            factor_config=factor_config,
        )
    assert component_state is not None
    assert H is not None and F is not None and Q is not None and P is not None
    return KalmanDFMState(
        ordered_assets=tuple(ordered_returns.columns.tolist()),
        distribution=distribution,
        num_global_factors=factor_config.num_global_factors,
        num_block_factors=factor_config.num_block_factors,
        mean=mean,
        std=std,
        H=H,
        F=F,
        factors=component_state,
        Q=Q,
        P=P,
    )


def update_kalman_state(
    history_returns: pd.DataFrame,
    previous_state: KalmanDFMState,
    *,
    factor_config: FactorModelConfig,
) -> KalmanDFMState:
    base_normalized = standardize_frame(history_returns.iloc[:-1])
    full_normalized = standardize_frame(history_returns)
    component_state = previous_state.factors.copy()
    H = F = Q = P = None
    mean = history_returns.mean(axis=0)
    std = history_returns.std(axis=0)

    for iteration in range(factor_config.kalman_update_iterations):
        normalized_returns = base_normalized if iteration == 0 else full_normalized
        if len(component_state) != len(normalized_returns):
            component_state = _extend_component_state_to_index(
                component_state,
                normalized_returns.index,
                previous_state.F if F is None else F,
            )
        component_state, H, F, Q, P = _run_kalman_iteration(
            normalized_returns,
            component_state=component_state,
            distribution=previous_state.distribution,
            factor_config=factor_config,
        )

    assert H is not None and F is not None and Q is not None and P is not None
    return KalmanDFMState(
        ordered_assets=previous_state.ordered_assets,
        distribution=previous_state.distribution,
        num_global_factors=previous_state.num_global_factors,
        num_block_factors=previous_state.num_block_factors,
        mean=mean,
        std=std,
        H=H,
        F=F,
        factors=component_state,
        Q=Q,
        P=P,
    )


def forecast_from_kalman_state(state: KalmanDFMState) -> pd.Series:
    normalized_prediction = state.H @ state.F @ state.factors.iloc[-1].to_numpy(dtype=float)
    prediction = normalized_prediction * state.std.to_numpy(dtype=float) + state.mean.to_numpy(dtype=float)
    return pd.Series(prediction, index=list(state.ordered_assets), dtype=float)


@dataclass
class DFMKalmanForecaster:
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

        initial_history = ordered_returns.iloc[:start_position]
        state = fit_kalman_state(
            initial_history,
            distribution=clusters.distribution,
            factor_config=self.factor_config,
        )
        first_date = decision_index[0]
        forecasts.loc[first_date, ordered_assets] = forecast_from_kalman_state(state)

        decision_positions = enumerate(decision_index[1:], start=start_position + 1)
        for decision_position, decision_date in tqdm(
            decision_positions,
            total=max(len(decision_index) - 1, 0),
            desc="DFM Kalman forecasts",
            leave=False,
        ):
            history_returns = ordered_returns.iloc[:decision_position]
            state = update_kalman_state(
                history_returns,
                state,
                factor_config=self.factor_config,
            )
            forecasts.loc[decision_date, ordered_assets] = forecast_from_kalman_state(state)

        return forecasts
