"""Research workflow helpers: artifacts, forecasting, metrics, model selection, and plots."""

from research.artifacts import ArtifactStore, RunArtifactPaths
from research.forecasting import (
    forecast_error_metrics,
    generate_model_forecasts,
    rehydrate_selection_outputs,
)
from research.parameter_tables import (
    estimate_arima_parameters,
    estimate_dfm_factor_parameters,
    estimate_var_parameters,
    estimate_vecm_parameters,
    selected_pair_assets,
    significance_stars,
)
from research.model_selection import (
    TimeSeriesCVResult,
    TimeSeriesFold,
    build_expanding_window_folds,
    time_series_cross_validate,
)

__all__ = [
    "ArtifactStore",
    "RunArtifactPaths",
    "TimeSeriesCVResult",
    "TimeSeriesFold",
    "build_expanding_window_folds",
    "forecast_error_metrics",
    "generate_model_forecasts",
    "rehydrate_selection_outputs",
    "estimate_arima_parameters",
    "estimate_dfm_factor_parameters",
    "estimate_var_parameters",
    "estimate_vecm_parameters",
    "selected_pair_assets",
    "significance_stars",
    "time_series_cross_validate",
]
