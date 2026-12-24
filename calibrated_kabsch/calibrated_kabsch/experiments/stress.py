"""Stress tests: the tracking of the test bodies is disturbed, the training data stays as it is.

STRESSES holds one entry per disturbance. A disturbance comes on top of the noise and dropout the dataset already has.
Every level is a test setting, not a measurement of a camera. An experiment config switches the tests on:

    "stress": {"levels": {"camera_noise": [0, 1, 2, 4]}, "fits": ["plain", "robust"]}

levels: per disturbance, the undisturbed level first (tattoos per segment: the number the dataset has). fits: names of FITS, the estimator settings for the test bodies'
motions and holds; the priors are always trained with the plain fit.

The random draws of a body, motion and disturbance are the same at every level: a tattoo missing at 10 % is also missing
at 25 %, a frame with outliers at 5 % has the same ones at 10 %, and the noise only grows.

K keeps its meaning under disturbance: the reference hold and the first K extra holds of the undisturbed body. If one of
them has no usable frame left, that K has no estimate, and its frames count as such.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import takewhile

import numpy as np

from calibrated_kabsch import parallel
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust.presets import get_preset
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.outliers import Markers, add_gross_outliers
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.experiments.methods.base import EvalBody, make_eval_body
from calibrated_kabsch.learning.folds import FoldData, body_targets
from calibrated_kabsch.learning.holds import hold_observations

OUTLIER_MM = 20.0
MAX_WORKERS = 6

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Stress:
    """A registry entry. disturb(trial, level, rng) -> the disturbed markers; undisturbed: the level that changes
    nothing, None if that depends on the dataset; on_holds: the calibration holds are disturbed too, not only the
    motions."""

    label: str
    unit: str
    undisturbed: float | None
    on_holds: bool
    disturb: Callable[[Trial, float, np.random.Generator], Markers]


def camera_noise(trial: Trial, sd_mm: float, rng: np.random.Generator) -> Markers:
    """Gaussian noise of this sd on each coordinate of every sighting."""
    return {
        frame: {m: xyz + rng.normal(size=3) * sd_mm / 1000.0 for m, xyz in sorted(trial.markers[frame].items())}
        for frame in trial.frames
    }


def missing_tattoos(trial: Trial, percent: float, rng: np.random.Generator) -> Markers:
    """Each sighting is lost with this probability, on its own. A frame that loses every tattoo stays, empty."""
    return {
        frame: {m: xyz for m, xyz in sorted(trial.markers[frame].items()) if rng.random() >= percent / 100.0}
        for frame in trial.frames
    }


def outliers(trial: Trial, percent: float, rng: np.random.Generator) -> Markers:
    """In this share of the frames one or two tattoos per segment jump OUTLIER_MM in a random direction."""
    everywhere, _ = add_gross_outliers(trial.markers, trial.segment_map, 1.0, OUTLIER_MM, rng, skip_frames=[])
    hit = set(rng.permutation(trial.frames)[: round(percent / 100.0 * len(trial.frames))].tolist())
    return {f: everywhere[f] if f in hit else trial.markers[f] for f in trial.frames}


def tattoos_per_segment(trial: Trial, number: float, rng: np.random.Generator) -> Markers:
    """Only the first `number` tattoos of each segment. Layouts place them by farthest-point sampling, so the first
    ones are spread out, as in a layout planned with fewer tattoos."""
    keep = set()
    for seg in SEGMENTS:
        keep |= set(sorted(m for m, (s, _) in trial.segment_map.items() if s == seg)[: int(number)])
    return {f: {m: xyz for m, xyz in trial.markers[f].items() if m in keep} for f in trial.frames}


STRESSES: dict[str, Stress] = {
    'camera_noise': Stress('Extra camera noise', 'mm sd per axis', 0, True, camera_noise),
    'missing_tattoos': Stress('Missing tattoos', '% of sightings', 0, False, missing_tattoos),
    'outliers': Stress(f'Outliers ({OUTLIER_MM:g} mm)', '% of frames', 0, False, outliers),
    'tattoos_per_segment': Stress('Tattoos per segment', 'tattoos', None, True, tattoos_per_segment),
}


@dataclass(frozen=True)
class Fit:
    """Estimator settings to compare under disturbance."""

    label: str
    estimator: EstimatorConfig


FITS: dict[str, Fit] = {
    'plain': Fit('Plain fit', EstimatorConfig()),
    'robust': Fit('Robust fit (full_huber preset)', EstimatorConfig(robust=get_preset('full_huber'))),
    # refuses a frame whose tattoos lie within 3 mm of a line instead of the default 1 mm; the limit was chosen after
    # the first stress test showed wrong poses from such frames
    'plain_line_3mm': Fit('Plain fit, line check 3 mm', EstimatorConfig(min_spread_m=0.003)),
}


@dataclass(frozen=True)
class StressConfig:
    """The "stress" key of an experiment config, checked."""

    levels: dict[str, list[float]]
    fits: list[str]

    def __post_init__(self) -> None:
        if unknown := set(self.levels) - set(STRESSES):
            raise ValueError(f'stress levels {sorted(unknown)}; known: {list(STRESSES)}')
        for name, levels in self.levels.items():
            first = STRESSES[name].undisturbed
            if not levels or first not in (None, levels[0]) or len(set(levels)) != len(levels):
                raise ValueError(
                    f'stress levels of {name}: each once, first the undisturbed level'
                    f'{"" if first is None else f" {first:g}"}, got {levels}'
                )
        if not self.levels:
            raise ValueError(f'stress levels: at least one of {list(STRESSES)}')
        if not self.fits or set(self.fits) - set(FITS) or len(set(self.fits)) != len(self.fits):
            raise ValueError(f'stress fits {self.fits}: each once, from {list(FITS)}')

    def conditions(self) -> list[Condition]:
        """Per fit: the undisturbed condition once, then every disturbed level."""
        return [
            condition
            for fit in self.fits
            for condition in (
                Condition('', 0.0, fit),
                *(Condition(name, float(x), fit) for name, levels in self.levels.items() for x in levels[1:]),
            )
        ]


@dataclass(frozen=True)
class Condition:
    """One level of one disturbance with one fit. stress '' is the undisturbed data."""

    stress: str
    level: float
    fit: str


def disturbed(trial: Trial, condition: Condition, body_id: str, motion: str, seed: int) -> Trial:
    """The trial as the camera would have seen it under this condition; truth and calibration frames stay."""
    if not condition.stress or (motion == HOLDS_MOTION and not STRESSES[condition.stress].on_holds):
        return trial
    if trial.calib_snapshot is not None:
        raise ValueError(f'{trial.name}: calibration positions given directly cannot be disturbed')
    draw = np.random.default_rng([seed, zlib.crc32(f'{condition.stress}/{body_id}/{motion}'.encode())])
    return replace(trial, markers=STRESSES[condition.stress].disturb(trial, condition.level, draw))


@dataclass(frozen=True)
class BodyTask:
    """What a worker needs for every condition of one body."""

    body_id: str
    family: str
    trials: dict[str, Trial]
    hold_indices: list[int]  # its holds in order, undisturbed
    conditions: list[Condition]
    ks: tuple[int, ...]
    seed: int


def stressed_body(task: BodyTask) -> tuple[str, list[EvalBody]]:
    """(body id, the body as a test body under every condition)."""
    out = []
    for c in task.conditions:
        trials = {motion: disturbed(t, c, task.body_id, motion, task.seed) for motion, t in task.trials.items()}
        targets = body_targets(trials, FITS[c.fit].estimator)
        usable = {h.index: h for h in hold_observations(trials[HOLDS_MOTION], targets[HOLDS_MOTION])}
        order = [usable[i] for i in takewhile(usable.__contains__, task.hold_indices)]
        tags = {'stress': c.stress, 'level': c.level, 'fit': c.fit}
        body = make_eval_body(task.body_id, task.family, targets, order, task.ks, tags)
        lost = tuple(k for k in task.ks if len(order) <= k < len(task.hold_indices))
        out.append(replace(body, lost_ks=lost))
    return task.body_id, out


def check_layout(d: FoldData, config: StressConfig) -> None:
    """The undisturbed level of tattoos_per_segment must be the number the dataset has, or its rows lie."""
    if 'tattoos_per_segment' not in config.levels:
        return
    said = config.levels['tattoos_per_segment'][0]
    for body_id in d.bodies:
        segments = [s for s, _ in d.trials[body_id][HOLDS_MOTION].segment_map.values()]
        if any(segments.count(seg) != said for seg in SEGMENTS):
            found = {seg: segments.count(seg) for seg in SEGMENTS}
            raise ValueError(f'tattoos_per_segment starts at {said:g}, but {body_id} has {found}')


def stressed_bodies(
    d: FoldData, config: StressConfig, ks: tuple[int, ...], seed: int, workers: int | None = None
) -> dict[str, list[EvalBody]]:
    """body id -> the body under every condition, for every body of a dataset."""
    check_layout(d, config)
    conditions = config.conditions()
    holds = {b: [h.index for h in d.orders[b]] for b in d.bodies}
    tasks = [BodyTask(b, d.family_of[b], d.trials[b], holds[b], conditions, tuple(ks), seed) for b in d.bodies]
    workers = workers or parallel.default_workers(MAX_WORKERS)
    logger.info('%d bodies under %d conditions, %d workers', len(tasks), len(conditions), workers)
    results: Iterator = (
        map(stressed_body, tasks) if workers == 1 else parallel.map_unordered(stressed_body, tasks, workers)
    )
    out = {}
    for body_id, bodies in results:
        out[body_id] = bodies
        logger.info('%d/%d bodies done', len(out), len(tasks))
    return out
