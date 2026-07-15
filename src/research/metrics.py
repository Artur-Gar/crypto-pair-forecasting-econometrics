from __future__ import annotations

import numpy as np
import pandas as pd

from core.types import MarketDataBundle, PairForecastStore, pair_key

DEFAULT_SIGNAL_BUCKETS = (0.50, 0.25, 0.10, 0.05)


def rmse(predicted: np.ndarray, realized: np.ndarray) -> float:
    errors = np.asarray(predicted, dtype=float) - np.asarray(realized, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) == 0:
        raise ValueError("No finite observations available for RMSE.")
    return float(np.sqrt(np.mean(errors**2)))


def mae(predicted: np.ndarray, realized: np.ndarray) -> float:
    errors = np.asarray(predicted, dtype=float) - np.asarray(realized, dtype=float)
    errors = errors[np.isfinite(errors)]
    if len(errors) == 0:
        raise ValueError("No finite observations available for MAE.")
    return float(np.mean(np.abs(errors)))


def identical_sign_pct(predicted: np.ndarray, realized: np.ndarray) -> float:
    value = _sign_match_pct(predicted, realized)
    if np.isnan(value):
        raise ValueError("No finite non-zero observations available for sign comparison.")
    return value


def _sign_match_pct(predicted: np.ndarray | pd.Series, realized: np.ndarray | pd.Series) -> float:
    predicted_values = np.asarray(predicted, dtype=float)
    realized_values = np.asarray(realized, dtype=float)
    mask = np.isfinite(predicted_values) & np.isfinite(realized_values) & (predicted_values != 0.0) & (realized_values != 0.0)
    if not np.any(mask):
        return float("nan")
    return float((np.sign(predicted_values[mask]) == np.sign(realized_values[mask])).mean() * 100.0)


def forecast_comparison_frame(
    data: MarketDataBundle,
    forecasts: PairForecastStore,
    *,
    evaluation_start_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return asset-level predicted and realized one-step log returns."""
    realized_next_returns = data.log_open.shift(-1) - data.log_open
    rows: list[pd.DataFrame] = []
    for pair in forecasts.pairs:
        key = pair_key(pair)
        predicted = forecasts.frame.loc[:, key].reindex(columns=list(pair))
        predicted = predicted.loc[predicted.index >= evaluation_start_date]
        realized = realized_next_returns.loc[predicted.index, list(pair)]
        for asset in pair:
            rows.append(
                pd.DataFrame(
                    {
                        "date": predicted.index,
                        "pair": key,
                        "asset": asset,
                        "series": f"{key} / {asset}",
                        "predicted_return": predicted.loc[:, asset].to_numpy(dtype=float),
                        "realized_return": realized.loc[:, asset].to_numpy(dtype=float),
                    }
                )
            )
    if not rows:
        return pd.DataFrame(
            columns=["date", "pair", "asset", "series", "predicted_return", "realized_return"]
        )
    comparison = pd.concat(rows, ignore_index=True)
    return comparison.replace([np.inf, -np.inf], np.nan).dropna()


def pair_direction_frame(
    data: MarketDataBundle,
    forecasts: PairForecastStore,
    *,
    evaluation_start_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return pair-level predicted and realized long-short relative returns."""
    realized_next_returns = data.log_open.shift(-1) - data.log_open
    rows: list[pd.DataFrame] = []
    for pair in forecasts.pairs:
        asset_1, asset_2 = pair
        key = pair_key(pair)
        predicted = forecasts.frame.loc[:, key].reindex(columns=[asset_1, asset_2])
        predicted = predicted.loc[predicted.index >= evaluation_start_date]
        realized = realized_next_returns.loc[predicted.index, [asset_1, asset_2]]
        predicted_long_short = predicted[asset_1] - predicted[asset_2]
        realized_long_short = realized[asset_1] - realized[asset_2]
        rows.append(
            pd.DataFrame(
                {
                    "date": predicted.index,
                    "pair": key,
                    "asset_1": asset_1,
                    "asset_2": asset_2,
                    "predicted_long_asset": np.where(predicted_long_short >= 0, asset_1, asset_2),
                    "predicted_short_asset": np.where(predicted_long_short >= 0, asset_2, asset_1),
                    "predicted_long_short_return": predicted_long_short.to_numpy(dtype=float),
                    "realized_long_short_return": realized_long_short.to_numpy(dtype=float),
                    "abs_long_short_forecast": np.abs(predicted_long_short.to_numpy(dtype=float)),
                }
            )
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "date",
                "pair",
                "asset_1",
                "asset_2",
                "predicted_long_asset",
                "predicted_short_asset",
                "predicted_long_short_return",
                "realized_long_short_return",
                "abs_long_short_forecast",
            ]
        )
    pair_comparison = pd.concat(rows, ignore_index=True)
    return pair_comparison.replace([np.inf, -np.inf], np.nan).dropna()


def long_short_direction_accuracy(pair_comparison: pd.DataFrame) -> float:
    return _sign_match_pct(
        pair_comparison["predicted_long_short_return"],
        pair_comparison["realized_long_short_return"],
    )


def forecast_summary_metrics(
    model_name: str,
    comparison: pd.DataFrame,
    pair_comparison: pd.DataFrame,
) -> dict[str, float | int | str]:
    asset_errors = comparison["predicted_return"] - comparison["realized_return"]
    long_short_errors = pair_comparison["predicted_long_short_return"] - pair_comparison["realized_long_short_return"]
    return {
        "model": model_name,
        "asset_rmse": float(np.sqrt(np.mean(asset_errors**2))),
        "asset_mae": float(np.mean(np.abs(asset_errors))),
        "asset_observations": int(len(asset_errors)),
        "long_short_rmse": float(np.sqrt(np.mean(long_short_errors**2))),
        "long_short_mae": float(np.mean(np.abs(long_short_errors))),
        "long_short_direction_pct": long_short_direction_accuracy(pair_comparison),
        "pair_observations": int(len(long_short_errors)),
    }



def long_short_signal_bucket_metrics(
    pair_comparison: pd.DataFrame,
    *,
    buckets: tuple[float, ...] = DEFAULT_SIGNAL_BUCKETS,
) -> pd.DataFrame:
    ranked = pair_comparison.sort_values("abs_long_short_forecast", ascending=False).reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for fraction in buckets:
        n_observations = max(1, int(np.ceil(len(ranked) * fraction)))
        bucket = ranked.iloc[:n_observations]
        errors = bucket["predicted_long_short_return"] - bucket["realized_long_short_return"]
        rows.append(
            {
                "bucket": f"top {int(fraction * 100)}% by |long-short forecast|",
                "pair_observations": int(len(bucket)),
                "mean_abs_long_short_forecast": float(bucket["abs_long_short_forecast"].mean()),
                "long_short_rmse": float(np.sqrt(np.mean(errors**2))),
                "long_short_mae": float(np.mean(np.abs(errors))),
                "long_short_direction_pct": long_short_direction_accuracy(bucket),
            }
        )
    return pd.DataFrame(rows)
