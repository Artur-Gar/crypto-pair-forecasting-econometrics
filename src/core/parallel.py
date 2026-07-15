from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from core.config import ExecutionConfig


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


def map_in_threads(
    items: Sequence[InputT],
    fn: Callable[[InputT], OutputT],
    *,
    execution: ExecutionConfig | None,
) -> list[OutputT]:
    """
    Apply a pure function to a sequence while preserving input order.

    The helper falls back to serial execution when parallel overhead would
    dominate or when threading is disabled in the experiment config.
    """
    if not items:
        return []
    if execution is None:
        return [fn(item) for item in items]

    should_parallelize = (
        execution.enable_thread_pool
        and execution.max_workers > 1
        and len(items) >= execution.min_parallel_tasks
    )
    if not should_parallelize:
        return [fn(item) for item in items]

    max_workers = min(execution.max_workers, len(items))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(fn, items))
