# Artifact Policy

Each experiment run is stored in a single directory under `artifacts/runs/`.

Minimal forecasting run bundle:

- `run_metadata.json`
- `clusters.csv`
- `selected_pairs.csv`
- `forecasts.pkl`
- `metrics.csv`

Keep debugging outputs outside the default run bundle unless they are needed for a specific investigation.
