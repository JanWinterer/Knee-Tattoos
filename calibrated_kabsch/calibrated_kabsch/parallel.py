"""A pool of single-threaded worker processes. Each worker runs numpy (and torch) on one thread, so parallel workers do
not oversubscribe the cores and every worker computes the same bits as a serial run."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

SINGLE_THREAD = {
    name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
}


@contextmanager
def environment(values: dict[str, str]) -> Iterator[None]:
    """Set environment variables for the block (child processes started in it inherit them)."""
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def map_unordered(function: Callable, tasks: Sequence, workers: int) -> Iterator:
    """function(task) for every task, in the order they finish."""
    with environment(SINGLE_THREAD):
        pool = multiprocessing.get_context('spawn').Pool(min(workers, len(tasks)))  # starts every worker now
    with pool:
        yield from pool.imap_unordered(function, tasks)


def default_workers(at_most: int) -> int:
    """One per core, at most this many."""
    return max(1, min(os.cpu_count() or 1, at_most))
