from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
from tqdm.auto import tqdm

from core.types import ClusterResult, MarketDataBundle, PairForecastStore, PairSelectionResult, pair_key, unique_assets
from models.benchmarks import RollingARIMAForecaster, RollingVARForecaster
from models.dfm_kalman import DFMKalmanForecaster
from models.dfm_pca import DFMPCAForecaster
from models.vecm import RollingVECMForecaster


def rehydrate_selection_outputs(
    *,
    market_data: MarketDataBundle,
    clusters: ClusterResult,
    pair_selection: PairSelectionResult,
) -> SimpleNamespace:
    pairs = tuple(pair_selection.pairs)
    return SimpleNamespace(
        market_data=market_data,
        clusters=clusters,
        pair_selection=pair_selection,
        pairs=pairs,
        pair_assets=unique_assets(pairs),
    )


def generate_model_forecasts(
    selection: SimpleNamespace,
    *,
    config: SimpleNamespace,
    models: Sequence[str],
    start_position: int,
    end_position: int,
) -> dict[str, PairForecastStore]:
    """Generate one-step return forecasts for the selected pair universe."""
    data = selection.market_data
    pairs = list(selection.pairs)
    pair_assets = list(selection.pair_assets)
    output: dict[str, PairForecastStore] = {}

    for model_name in tqdm(
        models,
        total=len(models),
        desc="Forecast models",
        leave=False,
        disable=len(models) <= 1,
    ):
        if model_name == "vecm":
            output[model_name] = RollingVECMForecaster(config.vecm, execution=config.execution).generate_forecasts(
                data,
                pairs=pairs,
                start_position=start_position,
                end_position=end_position,
            )
        elif model_name == "var":
            output[model_name] = RollingVARForecaster(
                config.benchmarks,
                rolling_window=config.vecm.rolling_window,
                execution=config.execution,
            ).generate_forecasts(
                data,
                pairs=pairs,
                start_position=start_position,
                end_position=end_position,
            )
        elif model_name == "arima":
            forecaster = RollingARIMAForecaster(
                config.benchmarks,
                rolling_window=config.vecm.rolling_window,
                execution=config.execution,
            )
            orders = forecaster.select_orders(
                data,
                assets=pair_assets,
                train_end_position=config.order_selection_position,
            )
            asset_forecasts = forecaster.generate_asset_forecasts(
                data,
                assets=pair_assets,
                start_position=start_position,
                end_position=end_position,
                orders=orders,
            )
            output[model_name] = PairForecastStore.from_asset_forecasts(asset_forecasts, pairs)
        elif model_name == "dfm_pca":
            asset_forecasts = DFMPCAForecaster(config.factor_model).generate_asset_forecasts(
                data,
                clusters=selection.clusters,
                start_position=start_position,
                end_position=end_position,
            )
            output[model_name] = PairForecastStore.from_asset_forecasts(asset_forecasts, pairs)
        elif model_name == "dfm_kalman":
            asset_forecasts = DFMKalmanForecaster(config.factor_model).generate_asset_forecasts(
                data,
                clusters=selection.clusters,
                start_position=start_position,
                end_position=end_position,
            )
            output[model_name] = PairForecastStore.from_asset_forecasts(asset_forecasts, pairs)
        else:
            raise ValueError(f"Unknown forecast model: {model_name!r}.")

    return output


def forecast_error_metrics(
    data: MarketDataBundle,
    forecasts: PairForecastStore,
) -> dict[str, float]:
    """Compute one-step-ahead asset-level forecast errors against realized log returns."""
    realized_next_returns = data.log_open.shift(-1) - data.log_open
    squared_errors: list[np.ndarray] = []
    absolute_errors: list[np.ndarray] = []

    for pair in forecasts.pairs:
        key = pair_key(pair)
        predicted = forecasts.frame.loc[:, key].reindex(columns=list(pair))
        realized = realized_next_returns.loc[predicted.index, list(pair)]
        errors = (predicted - realized).to_numpy(dtype=float).ravel()
        errors = errors[np.isfinite(errors)]
        if len(errors):
            squared_errors.append(errors**2)
            absolute_errors.append(np.abs(errors))

    if not squared_errors:
        raise ValueError("No finite forecast errors could be computed.")

    squared = np.concatenate(squared_errors)
    absolute = np.concatenate(absolute_errors)
    return {
        "rmse": float(np.sqrt(np.mean(squared))),
        "mae": float(np.mean(absolute)),
    }
