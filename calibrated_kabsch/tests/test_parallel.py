import os

import pytest

from calibrated_kabsch import parallel


def threads(task: int) -> tuple[int, str | None]:
    return task, os.environ.get('OMP_NUM_THREADS')


@pytest.mark.slow
def test_workers_run_every_task_on_one_thread(monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '7')
    assert sorted(parallel.map_unordered(threads, [3, 1, 2], workers=2)) == [(1, '1'), (2, '1'), (3, '1')]
    assert os.environ['OMP_NUM_THREADS'] == '7'


def test_default_workers_are_at_most_the_limit():
    assert parallel.default_workers(1) == 1 and 1 <= parallel.default_workers(4) <= 4
