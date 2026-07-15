from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BINANCE_BASE_URL = "https://api.binance.com"
BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "ignore",
]
BINANCE_NUMERIC_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]


@dataclass(frozen=True)
class BinanceDownloadRequest:
    symbols: tuple[str, ...]
    interval: str
    start_time: str | pd.Timestamp
    end_time: str | pd.Timestamp
    max_workers: int = 1
    sleep_seconds: float = 0.0
    limit_per_request: int = 1000
    timeout: float = 30.0
    base_url: str = BINANCE_BASE_URL


def interval_to_milliseconds(interval: str) -> int:
    """Convert a Binance interval like `1d` or `4h` into milliseconds."""
    if len(interval) < 2:
        raise ValueError(f"Invalid interval {interval!r}.")
    magnitude = int(interval[:-1])
    unit = interval[-1]
    unit_scale = {
        "m": 60_000,
        "h": 60 * 60_000,
        "d": 24 * 60 * 60_000,
        "w": 7 * 24 * 60 * 60_000,
    }
    if unit not in unit_scale:
        raise ValueError(
            f"Unsupported interval unit {unit!r}. Supported units are: {sorted(unit_scale)!r}."
        )
    return magnitude * unit_scale[unit]


def to_utc_timestamp_ms(value: str | pd.Timestamp) -> int:
    """Normalize a timestamp-like object to UTC milliseconds since epoch."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp() * 1000)


def build_requests_session(*, retries: int = 3, backoff_factor: float = 0.5) -> requests.Session:
    """Create a requests session with conservative retry settings for public endpoints."""
    session = requests.Session()
    retry_config = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_config)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "thesis-binance-downloader/1.0"})
    return session


def list_spot_symbols(
    *,
    quote_asset: str = "USDT",
    status: str = "TRADING",
    base_url: str = BINANCE_BASE_URL,
    timeout: float = 30.0,
    session: requests.Session | None = None,
) -> list[str]:
    """
    Fetch tradable Binance spot symbols for a given quote asset.

    The endpoint is public and does not require API keys.
    """
    active_session = session or build_requests_session()
    response = active_session.get(f"{base_url}/api/v3/exchangeInfo", timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    allowed_symbols: list[str] = []
    for item in payload.get("symbols", []):
        if item.get("quoteAsset") != quote_asset:
            continue
        if item.get("status") != status:
            continue
        if not item.get("isSpotTradingAllowed", True):
            continue
        permissions = item.get("permissions", [])
        if permissions and "SPOT" not in permissions:
            continue
        allowed_symbols.append(str(item["symbol"]))
    return sorted(allowed_symbols)


def fetch_symbol_klines(
    symbol: str,
    *,
    interval: str,
    start_time: str | pd.Timestamp,
    end_time: str | pd.Timestamp,
    base_url: str = BINANCE_BASE_URL,
    timeout: float = 30.0,
    sleep_seconds: float = 0.0,
    limit_per_request: int = 1000,
    session: requests.Session | None = None,
) -> list[list[object]]:
    """
    Download all klines for one symbol by paginating the public Binance REST endpoint.

    `end_time` is treated as an inclusive upper bound on kline open time.
    """
    interval_ms = interval_to_milliseconds(interval)
    start_ms = to_utc_timestamp_ms(start_time)
    end_ms = to_utc_timestamp_ms(end_time)
    if end_ms < start_ms:
        raise ValueError("end_time must be greater than or equal to start_time.")

    active_session = session or build_requests_session()
    rows: list[list[object]] = []
    next_start = start_ms

    while next_start <= end_ms:
        response = active_session.get(
            f"{base_url}/api/v3/klines",
            params={
                "symbol": symbol,
                "interval": interval,
                "startTime": next_start,
                "endTime": end_ms,
                "limit": limit_per_request,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break

        rows.extend(batch)
        last_open_time = int(batch[-1][0])
        candidate_start = last_open_time + interval_ms
        if candidate_start <= next_start:
            break
        next_start = candidate_start

        if len(batch) < limit_per_request:
            break
        if sleep_seconds > 0.0:
            time.sleep(sleep_seconds)

    return rows


def klines_to_frame(symbol: str, klines: Sequence[Sequence[object]]) -> pd.DataFrame:
    """Convert raw Binance kline payloads into a typed long DataFrame."""
    frame = pd.DataFrame(list(klines), columns=BINANCE_KLINE_COLUMNS)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "symbol",
                "close_time",
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
            ]
        )

    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True).dt.tz_localize(None)
    for column in BINANCE_NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["number_of_trades"] = pd.to_numeric(frame["number_of_trades"], errors="coerce").astype("Int64")
    frame["symbol"] = str(symbol)
    return frame[
        [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "symbol",
            "close_time",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
    ]


def download_binance_history(request: BinanceDownloadRequest) -> pd.DataFrame:
    """
    Download historical Binance klines for many symbols into one long DataFrame.

    Parallelism is intentionally modest because the public API can rate-limit bursts.
    """
    symbols = tuple(sorted({str(symbol).upper() for symbol in request.symbols}))
    if not symbols:
        raise ValueError("At least one symbol is required for download.")

    def download_one(symbol: str) -> pd.DataFrame:
        session = build_requests_session()
        rows = fetch_symbol_klines(
            symbol,
            interval=request.interval,
            start_time=request.start_time,
            end_time=request.end_time,
            base_url=request.base_url,
            timeout=request.timeout,
            sleep_seconds=request.sleep_seconds,
            limit_per_request=request.limit_per_request,
            session=session,
        )
        return klines_to_frame(symbol, rows)

    if request.max_workers > 1 and len(symbols) > 1:
        max_workers = min(request.max_workers, len(symbols))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            frames = list(executor.map(download_one, symbols))
    else:
        frames = [download_one(symbol) for symbol in symbols]

    combined = pd.concat(frames, axis=0, ignore_index=True)
    if combined.empty:
        return combined
    return combined.sort_values(["symbol", "open_time"], ascending=[True, True]).reset_index(drop=True)
