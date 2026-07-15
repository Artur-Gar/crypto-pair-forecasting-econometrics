from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from core.config import BenchmarkConfig, ExecutionConfig
from core.types import MarketDataBundle, Pair, PairForecastStore, normalize_pair, pair_key
from core.parallel import map_in_threads


warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings(
    "ignore",
    message="Non-invertible starting MA parameters found.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="Non-stationary starting autoregressive parameters found.*",
    category=UserWarning,
)


@dataclass
class RollingVARForecaster:
    config: BenchmarkConfig
    rolling_window: int | None = 90
    execution: ExecutionConfig | None = None

    def _window_start(self, decision_position: int) -> int:
        if self.rolling_window is None:
            return 0
        return max(0, decision_position - self.rolling_window)

    def generate_forecasts(
        self,
        data: MarketDataBundle,
        *,
        pairs: list[Pair],
        start_position: int,
        end_position: int,
    ) -> PairForecastStore:
        normalized_pairs = [normalize_pair(pair) for pair in pairs]
        # These are the dates for which the model makes forecasts
        decision_index = data.price_index[start_position:end_position]
        columns = [(pair_key(pair), asset) for pair in normalized_pairs for asset in pair]
        forecasts = pd.DataFrame(
            index=decision_index,
            columns=pd.MultiIndex.from_tuples(columns, names=["pair", "asset"]),
            dtype=float,
        )
        pair_inputs = [
            (
                pair_offset * 2,
                data.returns.loc[:, list(pair)],
            )
            for pair_offset, pair in enumerate(normalized_pairs)
        ]

        decision_positions = enumerate(decision_index, start=start_position)
        for decision_position, decision_date in tqdm(
            decision_positions,
            total=len(decision_index),
            desc="VAR forecasts",
            leave=False,
        ):
            train_start = self._window_start(decision_position)

            def forecast_pair(item: tuple[int, pd.DataFrame]) -> tuple[int, np.ndarray]:
                offset, pair_returns = item
                train_returns = pair_returns.iloc[train_start:decision_position]
                model = VAR(train_returns)
                maxlags = max(1, min(self.config.var_maxlags, len(train_returns) - 1))
                minlags = min(max(1, self.config.var_minlags), maxlags)
                selected = model.fit(maxlags=maxlags, ic="aic")
                lag = max(int(selected.k_ar), minlags)
                fitted = selected if lag == int(selected.k_ar) else model.fit(lag)
                forecast = fitted.forecast(train_returns.values[-lag:], steps=1)[0]
                return offset, np.asarray(forecast, dtype=float)

            pair_results = map_in_threads(pair_inputs, forecast_pair, execution=self.execution)
            row = np.empty(len(columns), dtype=float)
            for offset, forecast in pair_results:
                row[offset : offset + 2] = forecast
            forecasts.loc[decision_date] = row

        return PairForecastStore.from_pair_forecasts(forecasts, normalized_pairs)


@dataclass
class RollingARIMAForecaster:
    config: BenchmarkConfig
    rolling_window: int | None = None
    execution: ExecutionConfig | None = None
    _selected_order_cache: dict[tuple[int, tuple[str, ...], int], dict[str, tuple[int, int, int]]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def _window_start(self, decision_position: int) -> int:
        if self.rolling_window is None:
            return 0
        return max(0, decision_position - self.rolling_window)

    def select_orders(
        self,
        data: MarketDataBundle,
        *,
        assets: list[str],
        train_end_position: int,
    ) -> dict[str, tuple[int, int, int]]:
        cache_key = (id(data.returns), tuple(assets), train_end_position)
        cached = self._selected_order_cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        candidate_orders = list(
            product(
                range(1, self.config.arima_max_p + 1),
                [self.config.arima_d],
                range(0, self.config.arima_max_q + 1),
            )
        )

        def select_asset_order(asset: str) -> tuple[str, tuple[int, int, int]]:
            train_series = data.returns.loc[:, asset].iloc[:train_end_position]
            best_aic = float("inf")
            best_order = candidate_orders[0]
            for order in candidate_orders:
                try:
                    fit = ARIMA(train_series, order=order).fit()
                except Exception:
                    continue
                if fit.aic < best_aic:
                    best_aic = fit.aic
                    best_order = order
            return asset, best_order

        orders = dict(map_in_threads(assets, select_asset_order, execution=self.execution))
        self._selected_order_cache[cache_key] = orders.copy()
        return orders

    def generate_asset_forecasts(
        self,
        data: MarketDataBundle,
        *,
        assets: list[str],
        start_position: int,
        end_position: int,
        orders: dict[str, tuple[int, int, int]] | None = None,
    ) -> pd.DataFrame:
        selected_orders = orders or self.select_orders(data, assets=assets, train_end_position=start_position)
        decision_index = data.price_index[start_position:end_position]
        forecasts = pd.DataFrame(index=decision_index, columns=assets, dtype=float)
        asset_series = [(asset_offset, data.returns.loc[:, asset]) for asset_offset, asset in enumerate(assets)]

        decision_positions = enumerate(decision_index, start=start_position)
        for decision_position, decision_date in tqdm(
            decision_positions,
            total=len(decision_index),
            desc="ARIMA forecasts",
            leave=False,
        ):
            window_start = self._window_start(decision_position)

            def forecast_asset(item: tuple[int, pd.Series]) -> tuple[int, float]:
                offset, asset_series_view = item
                train_series = asset_series_view.iloc[window_start:decision_position]
                asset = str(asset_series_view.name)
                fitted = ARIMA(train_series, order=selected_orders[asset]).fit()
                return offset, float(fitted.forecast().iloc[0])

            asset_results = map_in_threads(asset_series, forecast_asset, execution=self.execution)
            row = np.empty(len(assets), dtype=float)
            for offset, forecast in asset_results:
                row[offset] = forecast
            forecasts.loc[decision_date] = row
        return forecasts
