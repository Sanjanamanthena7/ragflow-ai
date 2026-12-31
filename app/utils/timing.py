"""A tiny stopwatch used to measure latencies."""

from __future__ import annotations

import time
from types import TracebackType


class Timer:
    """Context manager that records elapsed milliseconds in :attr:`ms`.

    >>> with Timer() as t:
    ...     pass
    >>> t.ms >= 0
    True
    """

    def __init__(self) -> None:
        self.ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.ms = (time.perf_counter() - self._start) * 1000.0
