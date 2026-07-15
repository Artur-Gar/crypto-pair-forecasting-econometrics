# Crypto Pair Forecasting With Cointegration And Dynamic Factors

## General overview

This repository is a reproducible research project on forecasting relative cryptocurrency pair movements. The motivation comes from pair trading, where the central question is not whether each asset rises or falls in absolute terms, but which asset in a pair will outperform the other. The project asks whether cointegration-based and factor-based econometric models contain useful relative-return signal for cryptocurrency pairs beyond simple benchmark models.
The empirical setting is deliberately difficult: daily cryptocurrency returns are noisy, volatile, and strongly affected by broad market shocks.

## Technical overview

The pipeline starts from daily Binance USDT price data. Stablecoins, incomplete listings, assets with internal data gaps, and assets with insufficient usable history are removed. Log prices and log returns are then constructed, and the sample is split chronologically into training and held-out test periods.

A key methodological issue is multiple testing. Testing cointegration across all possible cryptocurrency pairs would create a large family-wise false-positive risk. To reduce this burden, the project first groups assets into stable clusters using rolling-window hierarchical clustering, then applies Johansen cointegration tests only within retained clusters. Selected cointegrated pairs (with 99% significance) are forecast with pair-specific models and with broader factor models, and all forecasts are evaluated on held-out data.

The forecasting comparison includes:

- **ARIMA**: individual asset history only;
- **VAR**: short-run interaction between two assets;
- **VECM**: long-run cointegration and error correction;
- **DFM PCA**: common global and cluster-level latent factors;
- **DFM Kalman**: dynamically refined latent factor estimates.

The main evaluation object is the predicted long-short return of a pair. If the model predicts asset A to outperform asset B, the corresponding pair signal is long A and short B. The key metric is therefore `long_short_direction_pct`, which measures whether the predicted relative direction matches the realized relative direction.

**Full report**: [docs/Term_paper_BS_in_Economics.pdf](docs/Term_paper_BS_in_Economics.pdf)

## Key techniques

- **Chronological train/test design**: all evaluation is performed without random shuffling, preserving the time-series structure of the data.
- **Rolling-window consensus clustering**: assets are clustered repeatedly over rolling windows, and the resulting co-clustering stability is used to form fixed clusters for the research sample.
- **Multiple-testing reduction**: cointegration tests are restricted to assets inside stable clusters, reducing the number of tested pairs and the associated FWER risk compared with testing all possible pairs.
- **Johansen cointegration testing**: candidate pairs are selected using tests on log-price levels, consistent with the VECM assumption of non-stationary prices with stationary linear combinations.
- **Greedy pair selection**: cointegrated pairs are sorted by test strength and filtered to limit repeated use of the same asset.
- **ARIMA and VAR benchmarks**: ARIMA tests whether individual asset history is enough, while VAR tests whether short-run pair interactions add information.
- **VECM error correction**: VECM uses both short-run return dynamics and the previous-period deviation from the estimated cointegration relation.
- **Dynamic Factor Models**: DFM extracts common latent drivers of cryptocurrency returns, separating broad market, cluster-level, and idiosyncratic components.
- **Kalman Filter refinement**: the Kalman version starts from PCA factors and iteratively updates latent factor estimates using a state-space representation with process and measurement uncertainty.
- **Signal-strength buckets**: forecasts are also evaluated after filtering to the top 50%, 25%, 10%, and 5% by absolute predicted long-short return.

## Results

The dendrogram below illustrates the fixed clustering structure used before cointegration screening and factor modeling.

![Consensus clustering dendrogram](docs/figures/Dendrogram.png)

The Kalman DFM diagnostics below show the convergence of latent factor AR(1) coefficients and factor-loading coefficients used in the state-space refinement. The estimated parameters are numerically stable: block and idiosyncratic coefficients flatten after the early iterations, while the remaining movement of the global factor occurs on a very small scale. This supports the interpretation that the Kalman step refines the PCA-based factor estimates rather than introducing unstable parameter drift, and it is reflected in a modest improvement over the PCA factor model in the held-out long-short direction metric.

![Kalman AR coefficient convergence](docs/figures/convergences.png)

![Kalman loading coefficient convergence](docs/figures/convergences_2.png)

### Evaluation summary

The completed saved notebook run shows that average RMSE and MAE are close across models. This is consistent with the volatility of daily cryptocurrency returns: one-day point forecasts are usually small relative to realized shocks, so error metrics alone do not clearly separate models.

| Model | Asset RMSE | Asset MAE | Long-short RMSE | Long-short MAE | Long-short direction % |
|---|---:|---:|---:|---:|---:|
| ARIMA | 0.046356 | 0.030977 | 0.045144 | 0.027028 | 47.31 |
| VAR | 0.046502 | 0.031005 | 0.044671 | 0.026515 | 48.19 |
| VECM | 0.046395 | 0.031012 | 0.044785 | 0.026478 | 49.56 |
| DFM PCA | 0.045256 | 0.030192 | 0.043268 | 0.025400 | 49.02 |
| DFM Kalman | 0.045314 | 0.030227 | 0.043336 | 0.025417 | 50.68 |

Pair-level direction is more informative for the pair-trading context. ARIMA and VAR do not improve when conditioning on larger forecast magnitudes; their direction accuracy deteriorates in the strongest-signal buckets. VECM improves as forecast strength increases, reaching 55.34% in the top 5% bucket. The Kalman-refined DFM has the strongest top-10% direction result among the factor models, reaching 55.12%.

| Model | Top 50% direction % | Top 25% direction % | Top 10% direction % | Top 5% direction % |
|---|---:|---:|---:|---:|
| ARIMA | 45.79 | 43.84 | 42.44 | 45.63 |
| VAR | 47.46 | 48.14 | 45.85 | 45.63 |
| VECM | 51.08 | 51.08 | 52.68 | 55.34 |
| DFM PCA | 51.37 | 51.86 | 51.22 | 51.46 |
| DFM Kalman | 51.27 | 52.45 | 55.12 | 52.43 |

**The main conclusion** is conservative: daily cryptocurrency returns are weakly predictable on average, and the models should not be interpreted as continuous all-weather trading systems. However, the high-signal bucket results suggest that models using cointegration or common-factor structure can provide modest relative-directional information. In this sense, VECM and DFM are better viewed as selective relative-value signal models than as unconditional daily return predictors.

## Report

Full paper available here:

[docs/Term_paper_BS_in_Economics.pdf](docs/Term_paper_BS_in_Economics.pdf)

## Repository structure

```text
.
├── data/
│   ├── raw/                       # raw and filtered CSV inputs
│   └── processed/                 # chronological train/test CSV splits
├── docs/
│   ├── Dendrogram.png             # consensus clustering dendrogram
│   ├── convergences.png           # Kalman AR(1) coefficient convergence
│   └── convergences_2.png         # Kalman loading coefficient convergence
├── notebooks/
│   ├── 00_download_binance_data.ipynb
│   ├── 01_data_and_selection.ipynb
│   ├── 02_pairs_selection.ipynb
│   ├── 03_forecasts_all_models.ipynb
│   └── 04_parameter_tables.ipynb
├── src/
│   ├── core/                      # shared configs, types, and parallel helpers
│   ├── data/                      # data loading, preprocessing, and Binance utilities
│   ├── models/                    # ARIMA, VAR, VECM, DFM PCA, and DFM Kalman models
│   └── research/                  # clustering, cointegration, metrics, plots, and artifacts
├── artifacts/runs/                # compact run outputs and metadata
├── pyproject.toml
└── README.md
```

## Key commands

Install dependencies:

```powershell
poetry install
```

## Reproducibility / notebooks

The research workflow is organized as sequential notebooks:

1. `00_download_binance_data.ipynb` downloads Binance data.
2. `01_data_and_selection.ipynb` filters the universe and creates chronological train/test data.
3. `02_pairs_selection.ipynb` builds clusters and selects cointegrated pairs.
4. `03_forecasts_all_models.ipynb` introduces the model formulas, gives brief methodological notes, and generates forecasts and evaluation tables.
5. `04_parameter_tables.ipynb` produces model parameter and significance tables.

Compact run metadata and selected outputs are stored under `artifacts/runs/run_pairs_08062024_default`.
