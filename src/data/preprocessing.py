from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def drop_symbols_missing_last_observation(panel: pd.DataFrame) -> pd.DataFrame:
    mask = panel.iloc[-1].notna()
    return panel.loc[:, mask]


def filter_by_min_history_ratio(panel: pd.DataFrame, min_history_ratio: float) -> pd.DataFrame:
    observed_ratio = panel.notna().mean(axis=0)
    keep = observed_ratio >= min_history_ratio
    return panel.loc[:, keep]


def apply_column_filter(panels: dict[str, pd.DataFrame], columns: Iterable[str]) -> dict[str, pd.DataFrame]:
    ordered_columns = [column for column in columns if column in panels["open"].columns]
    return {name: panel.loc[:, ordered_columns].copy() for name, panel in panels.items()}


def apply_row_mask(panels: dict[str, pd.DataFrame], row_mask: pd.Series) -> dict[str, pd.DataFrame]:
    return {name: panel.loc[row_mask].copy() for name, panel in panels.items()}


def enforce_complete_panel(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    row_mask = panels["open"].notna().all(axis=1)
    panels = apply_row_mask(panels, row_mask)
    if panels["high"].isna().any().any() or panels["low"].isna().any().any():
        raise ValueError("High/low panels still contain missing values after open-panel filtering.")
    return panels


def attach_inferred_datetime_frequency(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Preserve regular datetime spacing for statsmodels without changing observations."""
    index = panels["open"].index
    if not isinstance(index, pd.DatetimeIndex) or index.freq is not None:
        return panels

    inferred_frequency = pd.infer_freq(index)
    if inferred_frequency is None:
        return panels

    regular_index = pd.DatetimeIndex(index, freq=inferred_frequency, name=index.name)
    updated = {}
    for name, panel in panels.items():
        panel = panel.copy()
        panel.index = regular_index
        updated[name] = panel
    return updated


def to_log_prices(panel: pd.DataFrame) -> pd.DataFrame:
    if (panel <= 0).any().any():
        raise ValueError("Prices must be strictly positive before log transformation.")
    return np.log(panel)


def to_returns(log_prices: pd.DataFrame) -> pd.DataFrame:
    returns = log_prices.diff().dropna()
    returns.columns = log_prices.columns
    return returns
