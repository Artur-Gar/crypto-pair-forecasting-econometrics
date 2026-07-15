from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import pandas as pd


Pair = tuple[str, str]


def normalize_pair(pair: Sequence[str]) -> Pair:
    if len(pair) != 2:
        raise ValueError(f"Expected a pair of length 2, got {pair!r}.")
    return (str(pair[0]), str(pair[1]))


def pair_key(pair: Pair) -> str:
    left, right = normalize_pair(pair)
    return f"{left}__{right}"


def unique_assets(pairs: Iterable[Pair]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for pair in pairs:
        for asset in normalize_pair(pair):
            if asset not in seen:
                seen.add(asset)
                ordered.append(asset)
    return ordered


@dataclass(frozen=True)
class MarketDataBundle:
    raw_open: pd.DataFrame
    raw_high: pd.DataFrame
    raw_low: pd.DataFrame
    log_open: pd.DataFrame
    returns: pd.DataFrame

    @property
    def assets(self) -> list[str]:
        return self.log_open.columns.tolist()

    @property
    def price_index(self) -> pd.Index:
        return self.raw_open.index

    @property
    def return_index(self) -> pd.Index:
        return self.returns.index

    def subset_assets(self, assets: Sequence[str]) -> "MarketDataBundle":
        cols = list(assets)
        return MarketDataBundle(
            raw_open=self.raw_open.loc[:, cols],
            raw_high=self.raw_high.loc[:, cols],
            raw_low=self.raw_low.loc[:, cols],
            log_open=self.log_open.loc[:, cols],
            returns=self.returns.loc[:, cols],
        )

    def sort_assets(self, assets: Sequence[str]) -> "MarketDataBundle":
        return self.subset_assets(assets)


@dataclass(frozen=True)
class PreprocessingReport:
    initial_asset_count: int
    final_asset_count: int
    initial_observation_count: int
    final_observation_count: int
    dropped_symbols: tuple[str, ...]


@dataclass(frozen=True)
class ClusterResult:
    labels: pd.Series
    sort_order: tuple[str, ...]
    distribution: tuple[int, ...]

    def assets_in_cluster(self, cluster_id: int) -> list[str]:
        mask = self.labels == cluster_id
        return self.labels.index[mask].tolist()

    @property
    def assets(self) -> list[str]:
        return self.labels.index.tolist()


@dataclass(frozen=True)
class PairSelectionResult:
    table: pd.DataFrame
    pairs: tuple[Pair, ...]


@dataclass(frozen=True)
class PairForecastStore:
    frame: pd.DataFrame
    pairs: tuple[Pair, ...]

    @classmethod
    def from_asset_forecasts(
        cls,
        asset_forecasts: pd.DataFrame,
        pairs: Sequence[Pair],
    ) -> "PairForecastStore":
        normalized_pairs = tuple(normalize_pair(pair) for pair in pairs)
        data: dict[tuple[str, str], pd.Series] = {}
        for pair in normalized_pairs:
            key = pair_key(pair)
            for asset in pair:
                data[(key, asset)] = asset_forecasts.loc[:, asset]
        frame = pd.DataFrame(data, index=asset_forecasts.index)
        frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["pair", "asset"])
        return cls(frame=frame, pairs=normalized_pairs)

    @classmethod
    def from_pair_forecasts(
        cls,
        pair_forecasts: pd.DataFrame,
        pairs: Sequence[Pair],
    ) -> "PairForecastStore":
        if not isinstance(pair_forecasts.columns, pd.MultiIndex):
            raise TypeError("Pair-specific forecasts must use a MultiIndex with (pair, asset).")
        normalized_pairs = tuple(normalize_pair(pair) for pair in pairs)
        return cls(frame=pair_forecasts, pairs=normalized_pairs)

    @property
    def decision_index(self) -> pd.Index:
        return self.frame.index

    def get_pair_forecast(self, date: pd.Timestamp | str, pair: Pair) -> pd.Series:
        key = pair_key(normalize_pair(pair))
        return self.frame.loc[date, key]
