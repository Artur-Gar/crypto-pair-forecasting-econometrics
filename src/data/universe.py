from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def extract_base_asset(symbol: str, quote_asset: str = "USDT") -> str:
    if not symbol.endswith(quote_asset):
        raise ValueError(f"Symbol {symbol!r} does not end with quote asset {quote_asset!r}.")
    return symbol[: -len(quote_asset)]


def filter_quote_asset(raw_history: pd.DataFrame, quote_asset: str = "USDT") -> pd.DataFrame:
    """Keep only symbols quoted in the requested quote asset."""
    return raw_history.loc[raw_history["symbol"].str.endswith(quote_asset)].copy()


def filter_symbols_by_base_assets(
    panel: pd.DataFrame,
    allowed_base_assets: Iterable[str],
    quote_asset: str = "USDT",
) -> pd.DataFrame:
    allowed = {base.upper() for base in allowed_base_assets}
    keep_columns = [symbol for symbol in panel.columns if extract_base_asset(symbol, quote_asset) in allowed]
    return panel.loc[:, keep_columns]


def drop_symbols_by_base_assets(
    panel: pd.DataFrame,
    dropped_base_assets: Iterable[str],
    quote_asset: str = "USDT",
) -> pd.DataFrame:
    dropped = {base.upper() for base in dropped_base_assets}
    keep_columns = [symbol for symbol in panel.columns if extract_base_asset(symbol, quote_asset) not in dropped]
    return panel.loc[:, keep_columns]
