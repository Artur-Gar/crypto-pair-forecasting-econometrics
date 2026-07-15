from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
import json
from typing import Any, Mapping

import pandas as pd

from core.types import ClusterResult, PairForecastStore, PairSelectionResult


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(inner) for key, inner in value.items()}
    if isinstance(value, tuple | list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(_to_jsonable(item) for item in value)
    return value


@dataclass(frozen=True)
class RunArtifactPaths:
    root: Path
    run_metadata: Path
    clusters: Path
    selected_pairs: Path
    forecasts: Path
    metrics: Path

    @property
    def manifest(self) -> Path:
        # Backward-compatible alias for notebooks or scripts created before the rename.
        return self.run_metadata


class ArtifactStore:
    """
    Save one experiment run as a compact bundle.

    Minimal policy:
    - `run_metadata.json`
    - `clusters.csv`
    - `selected_pairs.csv`
    - `forecasts.pkl`
    - `metrics.csv`
    """

    def __init__(self, run_root: str | Path) -> None:
        root = Path(run_root)
        root.mkdir(parents=True, exist_ok=True)
        self.paths = RunArtifactPaths(
            root=root,
            run_metadata=root / "run_metadata.json",
            clusters=root / "clusters.csv",
            selected_pairs=root / "selected_pairs.csv",
            forecasts=root / "forecasts.pkl",
            metrics=root / "metrics.csv",
        )

    def save_run_metadata(self, payload: Mapping[str, Any]) -> Path:
        self.paths.run_metadata.write_text(
            json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.paths.run_metadata

    def load_run_metadata(self) -> dict[str, Any]:
        path = self.paths.run_metadata
        legacy_path = self.paths.root / "manifest.json"
        if not path.exists() and legacy_path.exists():
            path = legacy_path
        return json.loads(path.read_text(encoding="utf-8"))

    def save_manifest(self, payload: Mapping[str, Any]) -> Path:
        return self.save_run_metadata(payload)

    def load_manifest(self) -> dict[str, Any]:
        return self.load_run_metadata()

    def save_clusters(self, clusters: ClusterResult) -> Path:
        sort_rank = {asset: rank for rank, asset in enumerate(clusters.sort_order)}
        frame = pd.DataFrame(
            {
                "asset": clusters.labels.index,
                "cluster": clusters.labels.values,
                "sort_rank": [sort_rank[asset] for asset in clusters.labels.index],
            }
        )
        frame.to_csv(self.paths.clusters, index=False)
        return self.paths.clusters

    def load_clusters(self) -> ClusterResult:
        frame = pd.read_csv(self.paths.clusters)
        labels = pd.Series(frame["cluster"].to_numpy(), index=frame["asset"].tolist(), name="cluster")
        sort_order = tuple(frame.sort_values("sort_rank")["asset"].tolist())
        distribution = tuple(frame.sort_values(["cluster", "sort_rank"]).groupby("cluster").size().tolist())
        return ClusterResult(labels=labels, sort_order=sort_order, distribution=distribution)

    def save_selected_pairs(self, pair_selection: PairSelectionResult) -> Path:
        frame = pair_selection.table.copy()
        if "pair" in frame.columns:
            frame["asset_1"] = frame["pair"].apply(lambda pair: pair[0])
            frame["asset_2"] = frame["pair"].apply(lambda pair: pair[1])
            frame = frame.drop(columns=["pair"])
        frame.to_csv(self.paths.selected_pairs, index=False)
        return self.paths.selected_pairs

    def load_selected_pairs(self) -> PairSelectionResult:
        frame = pd.read_csv(self.paths.selected_pairs)
        frame["pair"] = list(zip(frame["asset_1"], frame["asset_2"], strict=False))
        pairs = tuple(frame["pair"].tolist())
        return PairSelectionResult(table=frame, pairs=pairs)  # type: ignore[arg-type]

    def load_forecasts(self) -> dict[str, PairForecastStore]:
        return pd.read_pickle(self.paths.forecasts)

    def save_metrics(self, metrics: pd.DataFrame) -> Path:
        metrics.to_csv(self.paths.metrics)
        return self.paths.metrics

    def load_metrics(self) -> pd.DataFrame:
        return pd.read_csv(self.paths.metrics, index_col=0)
