"""dropout: tattoos missing in bursts, as when a hand or the other leg covers them for a while.

Each tattoo is a two-state Markov chain over the frames: seen -> missing with probability p, missing ->
seen with probability q = 1 / mean_burst_frames, so bursts last mean_burst_frames on average and the share
of missing (frame, tattoo) pairs is rate = p / (p + q). The first frame starts from that share. A missing
tattoo is absent from its frame (never 0). The frames in MarkerContext.keep_frames are never touched.
All draws are made for every (frame, tattoo) of the input, so they do not depend on what is already missing.
ASSUMED: rate is the dropout of one real recording (sim/scenario.NOISE), the burst length is a test setting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.data.dataset import points_dict
from calibrated_kabsch.sim.artefacts.base import MarkerContext, MarkerFamily, Markers, check_range, markers_to_array
from calibrated_kabsch.sim.scenario import NOISE


@dataclass(frozen=True)
class Params:
    """rate: share of (frame, tattoo) pairs missing. mean_burst_frames: mean length of a gap, in frames."""

    rate: float = NOISE['dropout']
    mean_burst_frames: float = 5.0

    def __post_init__(self):
        check_range('rate', self.rate, 0.0, 0.99)
        check_range('mean_burst_frames', self.mean_burst_frames, 1.0)
        if self.rate / (1.0 - self.rate) > self.mean_burst_frames * (1 + 1e-12):  # else p(seen -> missing) > 1
            raise ValueError(
                f'rate {self.rate} needs bursts of at least {self.rate / (1.0 - self.rate):.2f} frames on average, '
                f'not {self.mean_burst_frames}'
            )


def missing_mask(params: Params, rng: np.random.Generator, n_frames: int, n_markers: int) -> np.ndarray:
    """(n_frames, n_markers) bool, True where the tattoo is missing."""
    recover = 1.0 / params.mean_burst_frames
    lose = params.rate * recover / (1.0 - params.rate)
    draws = rng.random((n_frames, n_markers))
    missing = np.zeros((n_frames, n_markers), dtype=bool)
    if n_frames:
        missing[0] = draws[0] < params.rate
    for t in range(1, n_frames):
        missing[t] = np.where(missing[t - 1], draws[t] >= recover, draws[t] < lose)
    return missing


def apply(markers: Markers, params: Params, rng: np.random.Generator, context: MarkerContext) -> Markers:
    """New markers dict with the dropped tattoos left out; the input is not changed."""
    frames, ids, array = markers_to_array(markers)
    missing = missing_mask(params, rng, len(frames), len(ids))
    missing[np.isin(frames, context.keep_frames)] = False
    array[missing] = np.nan
    return points_dict(frames, ids, array)


FAMILY = MarkerFamily('dropout', Params, apply, removes=True, amplitudes=('rate',))
