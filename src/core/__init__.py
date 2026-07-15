"""Core configuration, shared types, and low-level utilities."""

from core.config import (
    BenchmarkConfig,
    ExecutionConfig,
    FactorModelConfig,
    PathConfig,
    UniverseConfig,
    VECMConfig,
)
from core.parallel import map_in_threads
from core.types import (
    ClusterResult,
    MarketDataBundle,
    Pair,
    PairForecastStore,
    PairSelectionResult,
)

__all__ = [
    "BenchmarkConfig",
    "ClusterResult",
    "ExecutionConfig",
    "FactorModelConfig",
    "map_in_threads",
    "MarketDataBundle",
    "Pair",
    "PairForecastStore",
    "PairSelectionResult",
    "PathConfig",
    "UniverseConfig",
    "VECMConfig",
]
