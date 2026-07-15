from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_BINANCE_COLUMNS = {
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "symbol",
}


def load_binance_history(path: str | Path) -> pd.DataFrame:
    """Load a Binance-style OHLCV csv file with parsed timestamps."""
    frame = pd.read_csv(path, parse_dates=["open_time"])
    missing = REQUIRED_BINANCE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)!r}.")
    frame = frame.sort_values(["symbol", "open_time"], ascending=[True, True]).reset_index(drop=True)
    return frame


def pivot_ohlc_value(raw_history: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Pivot a long OHLCV table into a wide panel by timestamp and symbol."""
    if value_column not in raw_history.columns:
        raise KeyError(f"{value_column!r} is not present in the history table.")
    panel = raw_history.pivot_table(
        index="open_time",
        columns="symbol",
        values=value_column,
        aggfunc="first",
    )
    panel = panel.sort_index()
    panel.columns.name = None
    return panel


def write_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


def read_dataframe(path: str | Path, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)
