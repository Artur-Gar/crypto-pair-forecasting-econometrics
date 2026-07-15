from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from core.types import MarketDataBundle

REQUIRED_MARKET_COLUMNS = {"open_time", "open", "high", "low", "symbol"}
DEFAULT_SPLIT_PROPORTIONS = {"train": 0.80, "test": 0.20}


def market_data_from_long_history(history: pd.DataFrame) -> MarketDataBundle:
    """Build aligned price, log-price, and return matrices from a long OHLC table."""
    missing = REQUIRED_MARKET_COLUMNS.difference(history.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)!r}.")

    frame = history.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"])
    frame = frame.sort_values(["symbol", "open_time"]).reset_index(drop=True)

    panels = {
        column: frame.pivot_table(index="open_time", columns="symbol", values=column, aggfunc="first").sort_index()
        for column in ("open", "high", "low")
    }
    for panel in panels.values():
        panel.columns.name = None

    raw_open = panels["open"]
    raw_high = panels["high"]
    raw_low = panels["low"]

    if raw_open.isna().any().any() or raw_high.isna().any().any() or raw_low.isna().any().any():
        raise ValueError("Market data panels must not contain missing OHLC values.")
    if not (raw_open.index.equals(raw_high.index) and raw_open.index.equals(raw_low.index)):
        raise ValueError("Open/high/low indexes must be aligned.")
    if not (raw_open.columns.equals(raw_high.columns) and raw_open.columns.equals(raw_low.columns)):
        raise ValueError("Open/high/low columns must be aligned.")
    if (raw_open <= 0).any().any():
        non_positive = raw_open.columns[(raw_open <= 0).any(axis=0)].tolist()
        raise ValueError(f"Open prices must be strictly positive before log transformation: {non_positive!r}.")

    inferred_frequency = pd.infer_freq(raw_open.index)
    if inferred_frequency is not None and raw_open.index.freq is None:
        regular_index = pd.DatetimeIndex(raw_open.index, freq=inferred_frequency, name=raw_open.index.name)
        raw_open = raw_open.copy()
        raw_high = raw_high.copy()
        raw_low = raw_low.copy()
        raw_open.index = regular_index
        raw_high.index = regular_index
        raw_low.index = regular_index

    log_open = np.log(raw_open)
    returns = log_open.diff().dropna()
    returns.columns = log_open.columns

    return MarketDataBundle(raw_open=raw_open, raw_high=raw_high, raw_low=raw_low, log_open=log_open, returns=returns)


def load_market_data_from_filtered_csv(path: str | Path) -> MarketDataBundle:
    history = pd.read_csv(path, parse_dates=["open_time"])
    return market_data_from_long_history(history)


def split_market_data_by_proportions(
    market_data: MarketDataBundle,
    proportions: Mapping[str, float] | None = None,
) -> dict[str, MarketDataBundle]:
    """Chronologically split a bundle; by default, use final held-out train/test only."""
    split_proportions = dict(proportions or DEFAULT_SPLIT_PROPORTIONS)
    if tuple(split_proportions) != ("train", "test"):
        raise ValueError("This workflow expects exactly two ordered splits: 'train' and 'test'.")
    if not np.isclose(sum(split_proportions.values()), 1.0):
        raise ValueError("Split proportions must sum to 1.0.")

    n_dates = len(market_data.raw_open)
    train_end = int(np.floor(n_dates * split_proportions["train"]))
    if train_end < 3 or train_end >= n_dates - 1:
        raise ValueError("Split proportions produce an empty or too-short train/test split.")

    slices = {
        "train": slice(0, train_end),
        "test": slice(train_end, n_dates),
    }
    return {name: _slice_market_data(market_data, window) for name, window in slices.items()}


def _slice_market_data(market_data: MarketDataBundle, window: slice) -> MarketDataBundle:
    raw_open = market_data.raw_open.iloc[window]
    raw_high = market_data.raw_high.iloc[window]
    raw_low = market_data.raw_low.iloc[window]
    log_open = market_data.log_open.iloc[window]
    returns = log_open.diff().dropna()
    returns.columns = log_open.columns
    return MarketDataBundle(raw_open=raw_open, raw_high=raw_high, raw_low=raw_low, log_open=log_open, returns=returns)


def market_data_to_long_frame(market_data: MarketDataBundle) -> pd.DataFrame:
    """Convert model-ready matrices to a transparent long CSV table."""
    frames: list[pd.DataFrame] = []
    for symbol in market_data.assets:
        frame = pd.DataFrame(
            {
                "open_time": market_data.raw_open.index,
                "symbol": symbol,
                "open": market_data.raw_open[symbol].to_numpy(),
                "high": market_data.raw_high[symbol].to_numpy(),
                "low": market_data.raw_low[symbol].to_numpy(),
                "log_open": market_data.log_open[symbol].to_numpy(),
            }
        )
        returns = market_data.log_open[symbol].diff()
        frame["return"] = returns.to_numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "open_time"]).reset_index(drop=True)


def save_market_data_splits(
    splits: Mapping[str, MarketDataBundle],
    output_dir: str | Path,
    *,
    stem: str,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    target_names = {f"{stem}_{split_name}.csv" for split_name in splits}
    for stale_path in output_path.glob(f"{stem}_*.csv"):
        if stale_path.name not in target_names:
            stale_path.unlink()
    for split_name, split_data in splits.items():
        path = output_path / f"{stem}_{split_name}.csv"
        market_data_to_long_frame(split_data).to_csv(path, index=False)
        paths[split_name] = path
    return paths


def load_market_data_splits(
    input_dir: str | Path,
    *,
    stem: str,
    split_names: tuple[str, ...] | None = None,
) -> MarketDataBundle:
    input_path = Path(input_dir)
    frames = []
    for split_name in split_names or tuple(DEFAULT_SPLIT_PROPORTIONS):
        path = input_path / f"{stem}_{split_name}.csv"
        frames.append(pd.read_csv(path, parse_dates=["open_time"]))
    history = pd.concat(frames, ignore_index=True)
    return market_data_from_long_history(history)


def load_market_data_split(input_dir: str | Path, *, stem: str, split_name: str) -> MarketDataBundle:
    path = Path(input_dir) / f"{stem}_{split_name}.csv"
    return market_data_from_long_history(pd.read_csv(path, parse_dates=["open_time"]))
