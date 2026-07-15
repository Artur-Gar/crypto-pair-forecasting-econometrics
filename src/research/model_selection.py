from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from tqdm.auto import tqdm


@dataclass(frozen=True)
class TimeSeriesFold:
    """One chronological rolling-origin validation fold.

    Positions are integer locations in the price index. `train_end_position` is
    inclusive. `validation_end_position` is exclusive and marks the end of the
    chronological validation forecast block.
    """

    fold: int
    train_start_position: int
    train_end_position: int
    validation_start_position: int
    validation_end_position: int


@dataclass(frozen=True)
class TimeSeriesCVResult:
    best_candidate: str
    best_value: Any
    fold_metrics: pd.DataFrame
    mean_metrics: pd.DataFrame


def build_expanding_window_folds(
    *,
    n_observations: int,
    initial_train_size: int,
    validation_size: int,
    step_size: int | None = None,
    max_folds: int | None = None,
) -> list[TimeSeriesFold]:
    """Build expanding-window folds without shuffling or future leakage."""
    if initial_train_size < 2:
        raise ValueError("initial_train_size must be at least 2.")
    if validation_size < 1:
        raise ValueError("validation_size must be positive.")
    if initial_train_size + validation_size >= n_observations:
        raise ValueError("The first validation fold must fit inside the sample.")

    step = step_size or validation_size
    if step < 1:
        raise ValueError("step_size must be positive.")

    folds: list[TimeSeriesFold] = []
    validation_start = initial_train_size
    fold_number = 1
    # validation_end_position is exclusive. The final fold may be shorter than
    # validation_size so CV reaches the end of the available training sample.
    latest_validation_end = n_observations - 1
    while validation_start < latest_validation_end:
        validation_end = min(validation_start + validation_size, latest_validation_end)
        folds.append(
            TimeSeriesFold(
                fold=fold_number,
                train_start_position=0,
                train_end_position=validation_start - 1,
                validation_start_position=validation_start,
                validation_end_position=validation_end,
            )
        )
        if max_folds is not None and len(folds) >= max_folds:
            break
        validation_start += step
        fold_number += 1

    if not folds:
        raise ValueError("No valid time-series CV folds could be created.")
    return folds


def time_series_cross_validate(
    *,
    candidates: Mapping[str, Any],
    folds: list[TimeSeriesFold],
    evaluate_fold: Callable[[str, Any, TimeSeriesFold], Mapping[str, float]],
    selection_metric: str,
    greater_is_better: bool = True,
) -> TimeSeriesCVResult:
    """Evaluate each candidate on chronological folds and select by mean metric."""
    rows: list[dict[str, Any]] = []
    id_columns = [
        "candidate",
        "fold",
        "train_start_position",
        "train_end_position",
        "validation_start_position",
        "validation_end_position",
    ]

    for candidate_name, candidate_value in candidates.items():
        for fold in tqdm(folds, desc=f"CV {candidate_name}", leave=False):
            metrics = dict(evaluate_fold(candidate_name, candidate_value, fold))
            if selection_metric not in metrics:
                raise KeyError(f"Fold evaluator did not return {selection_metric!r}.")
            rows.append(
                {
                    "candidate": candidate_name,
                    "fold": fold.fold,
                    "train_start_position": fold.train_start_position,
                    "train_end_position": fold.train_end_position,
                    "validation_start_position": fold.validation_start_position,
                    "validation_end_position": fold.validation_end_position,
                    **metrics,
                }
            )

    fold_metrics = pd.DataFrame(rows)
    metric_columns = [column for column in fold_metrics.columns if column not in id_columns]
    mean_metrics = fold_metrics.groupby("candidate")[metric_columns].mean()
    mean_metrics = mean_metrics.sort_values(selection_metric, ascending=not greater_is_better)

    best_candidate = str(mean_metrics.index[0])
    return TimeSeriesCVResult(
        best_candidate=best_candidate,
        best_value=candidates[best_candidate],
        fold_metrics=fold_metrics,
        mean_metrics=mean_metrics,
    )
