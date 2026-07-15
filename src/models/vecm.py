from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from statsmodels.tsa.vector_ar.vecm import VECM, select_order

from core.config import ExecutionConfig, VECMConfig
from core.types import MarketDataBundle, Pair, PairForecastStore, normalize_pair, pair_key
from core.parallel import map_in_threads


@dataclass
class RollingVECMForecaster:
    config: VECMConfig
    execution: ExecutionConfig | None = None

    def _window_start(self, decision_position: int) -> int:
        if self.config.rolling_window is None:
            return 0
        return max(0, decision_position - self.config.rolling_window + 1)

    def _select_lag(self, train_pair: pd.DataFrame) -> int:
        maxlags = max(1, min(self.config.maxlags, len(train_pair) - 2))
        lag = select_order(
            data=train_pair,
            maxlags=maxlags,
            deterministic=self.config.deterministic,
            seasons=0,
        ).selected_orders["aic"]
        return max(int(lag or 1), 1)

    def _fit_pair(self, train_pair: pd.DataFrame):
        lag = self._select_lag(train_pair)
        model = VECM(
            train_pair,
            k_ar_diff=lag,
            coint_rank=self.config.coint_rank,
            deterministic=self.config.deterministic,
        )
        return model.fit()

    def _forecast_pair(self, train_pair: pd.DataFrame) -> np.ndarray:
        fit_result = self._fit_pair(train_pair)
        predicted_level = fit_result.predict(steps=1)[0]
        current_level = train_pair.iloc[-1].to_numpy(dtype=float)
        return predicted_level - current_level

    def generate_forecasts(
        self,
        data: MarketDataBundle,
        *,
        pairs: list[Pair],
        start_position: int,
        end_position: int,
    ) -> PairForecastStore:
        normalized_pairs = [normalize_pair(pair) for pair in pairs]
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
                data.log_open.loc[:, list(pair)],
            )
            for pair_offset, pair in enumerate(normalized_pairs)
        ]

        decision_positions = enumerate(decision_index, start=start_position)
        for decision_position, decision_date in tqdm(
            decision_positions,
            total=len(decision_index),
            desc="VECM forecasts",
            leave=False,
        ):
            train_start = self._window_start(decision_position)

            def forecast_pair(item: tuple[int, pd.DataFrame]) -> tuple[int, np.ndarray]:
                offset, pair_prices = item
                train_pair = pair_prices.iloc[train_start : decision_position + 1]
                return offset, self._forecast_pair(train_pair)

            pair_results = map_in_threads(pair_inputs, forecast_pair, execution=self.execution)
            row = np.empty(len(columns), dtype=float)
            for offset, forecast in pair_results:
                row[offset : offset + 2] = forecast
            forecasts.loc[decision_date] = row

        return PairForecastStore.from_pair_forecasts(forecasts, normalized_pairs)
