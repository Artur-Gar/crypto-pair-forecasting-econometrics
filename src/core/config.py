from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_STABLECOIN_BASES = frozenset(
    {
        # Major USD stablecoins and wrappers.
        "USDT",
        "USDC",
        "DAI",
        "FDUSD",
        "USDE",
        "SUSDE",
        "USDS",
        "PYUSD",
        "TUSD",
        "BUSD",
        "USDD",
        "USD0",
        "USD0PP",
        "RLUSD",
        "USD1",
        "USDG",
        "USDY",
        "USDF",
        "USDM",
        "USDP",
        "GUSD",
        "PAX",
        # DeFi, historical, or depegged stablecoin designs.
        "FRAX",
        "GHO",
        "CRVUSD",
        "LUSD",
        "DOLA",
        "MIM",
        "ALUSD",
        "SUSD",
        "HUSD",
        "FEI",
        "USTC",
        "USDN",
        "USN",
        "USDR",
        "USDK",
        "USDJ",
        "USDX",
        "USDL",
        "USK",
        "VAI",
        "MAI",
        "MIMATIC",
        "EUSD",
        "USDB",
        # Non-USD fiat stablecoins that should not be treated as risky crypto assets.
        "EURC",
        "EURS",
        "EURI",
        "AGEUR",
        "CEUR",
        "CUSD",
        "XSGD",
        "BRZ",
        "ZCHF",
    }
)


@dataclass(frozen=True)
class PathConfig:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    raw_data_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)
    notebooks_dir: Path = field(init=False)
    tests_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_data_dir", self.project_root / "data")
        object.__setattr__(self, "artifacts_dir", self.project_root / "artifacts")
        object.__setattr__(self, "notebooks_dir", self.project_root / "notebooks")
        object.__setattr__(self, "tests_dir", self.project_root / "tests")


@dataclass(frozen=True)
class UniverseConfig:
    quote_asset: str = "USDT"
    stablecoin_bases: frozenset[str] = DEFAULT_STABLECOIN_BASES
    drop_symbols_missing_last_observation: bool = True
    manual_drop_symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class VECMConfig:
    maxlags: int
    coint_rank: int
    deterministic: str
    rolling_window: int | None


@dataclass(frozen=True)
class FactorModelConfig:
    num_global_factors: int
    num_block_factors: int
    kalman_fit_iterations: int
    kalman_update_iterations: int
    use_full_process_covariance: bool
    # Diagonal measurement-noise scale for the Kalman DFM observation equation.
    # Set to 0.0 to recover the exact decomposition Y_t = H f_t.
    measurement_noise_scale: float = 0.05


@dataclass(frozen=True)
class BenchmarkConfig:
    arima_max_p: int
    arima_d: int
    arima_max_q: int
    var_minlags: int
    var_maxlags: int


@dataclass(frozen=True)
class ExecutionConfig:
    enable_thread_pool: bool
    max_workers: int
    min_parallel_tasks: int
