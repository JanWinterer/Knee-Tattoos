"""Settings of the robust per-segment fit, in one flat dataclass that is easy to save as JSON and to set from
the command line, and the one function that turns them into the steps a fit runs: RobustConfig.steps().

Three methods, each switched on its own; all are off by default:

    use_distance_pregate   steps/distance_pregate.py   before the first fit
    use_residual_gate      steps/residual_gate.py      in every reweighting iteration
    weight_function        steps/huber.py or tukey.py  in every reweighting iteration ('none': no soft weights)

There is no master switch: the robust fit is on exactly when at least one method is on. With every method
off (is_plain_kabsch) the estimator runs the plain Kabsch code path unchanged.

Every default number here (factors, scale floor, iteration limit, convergence tolerances) is an untuned
starting value, not an optimum. Changing one method's switch never changes the other methods' settings.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from calibrated_kabsch.core.robust.scale import SCALE_FLOOR_MM
from calibrated_kabsch.core.robust.steps import DistancePregate, HuberWeights, ResidualGate, TukeyWeights

# weight_function name -> reweighting step class (None: no soft weights)
WEIGHT_STEPS = {'none': None, 'huber': HuberWeights, 'tukey': TukeyWeights}
WEIGHT_FUNCTIONS = tuple(WEIGHT_STEPS)


@dataclass(frozen=True)
class RobustSteps:
    """The steps one fit runs, built by RobustConfig.steps().

    before_fit: steps with keep(calibration_points, current_points) -> (n,) bool, run once before the first fit.
    reweighting: steps with weights(scaled_residuals) -> (n,) in [0, 1], run in every loop iteration; their
        weights are multiplied.
    """
    before_fit: tuple = ()
    reweighting: tuple = ()

    @property
    def names(self) -> tuple[str, ...]:
        """Names of all steps in the order they run, e.g. ('distance_pregate', 'residual_gate', 'tukey')."""
        return tuple(step.name for step in self.before_fit + self.reweighting)


@dataclass(frozen=True)
class RobustConfig:
    """Settings of the robust fit. All parts off by default.

    use_distance_pregate: drop tattoos whose distances to the others changed too much, before any fit.
    pregate_factor: pre-gate threshold in scale units (scale.py).
    use_residual_gate: drop tattoos whose residual after a fit is too large, in every loop iteration.
    residual_gate_factor: residual gate threshold in scale units.
    weight_function: 'none' (every kept tattoo has weight 1), 'huber' or 'tukey'.
    tuning_constant: the weight function's constant c; None for its standard value (Huber 1.345, Tukey 4.685).
    scale_floor_mm: lower limit of every robust scale, mm.
    max_iterations: most reweighting iterations after the first fit.
    convergence_rotation_deg, convergence_translation_mm: the loop stops when the pose changes less than
        both of these between two iterations.
    """
    use_distance_pregate: bool = False
    pregate_factor: float = DistancePregate.factor
    use_residual_gate: bool = False
    residual_gate_factor: float = ResidualGate.factor
    weight_function: str = 'none'
    tuning_constant: float | None = None
    scale_floor_mm: float = SCALE_FLOOR_MM
    max_iterations: int = 20
    convergence_rotation_deg: float = 1e-3
    convergence_translation_mm: float = 1e-3

    def __post_init__(self) -> None:
        for name in ('use_distance_pregate', 'use_residual_gate'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be true or false, got {getattr(self, name)!r}.')
        if self.weight_function not in WEIGHT_STEPS:
            raise ValueError(f'weight_function must be one of {sorted(WEIGHT_STEPS)}, '
                             f'got {self.weight_function!r}.')
        for name in ('pregate_factor', 'residual_gate_factor', 'scale_floor_mm'):
            if not _is_number(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a number above 0, got {getattr(self, name)!r}.')
        if self.tuning_constant is not None and (not _is_number(self.tuning_constant) or self.tuning_constant <= 0):
            raise ValueError(f'tuning_constant must be a number above 0, or null for the standard constant, '
                             f'got {self.tuning_constant!r}.')
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError(f'max_iterations must be a whole number of at least 1, got {self.max_iterations!r}.')
        for name in ('convergence_rotation_deg', 'convergence_translation_mm'):
            if not _is_number(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a number of 0 or more, got {getattr(self, name)!r}.')

    def steps(self) -> RobustSteps:
        """The steps this configuration includes, with their settings. The only place that maps the switches
        above to step objects."""
        before_fit, reweighting = [], []
        if self.use_distance_pregate:
            before_fit.append(DistancePregate(factor=self.pregate_factor, scale_floor_mm=self.scale_floor_mm))
        if self.use_residual_gate:
            reweighting.append(ResidualGate(factor=self.residual_gate_factor))
        weight_step = WEIGHT_STEPS[self.weight_function]
        if weight_step is not None:
            constant = {} if self.tuning_constant is None else {'tuning_constant': self.tuning_constant}
            reweighting.append(weight_step(**constant))
        return RobustSteps(tuple(before_fit), tuple(reweighting))

    @property
    def parts_on(self) -> tuple[str, ...]:
        """Names of the steps that are on, in the order they run, e.g. ('distance_pregate', 'huber')."""
        return self.steps().names

    @property
    def is_plain_kabsch(self) -> bool:
        """True when every step is off: the fit is plain Kabsch."""
        return not self.parts_on

    @property
    def runs_loop(self) -> bool:
        """True when the reweighting loop runs: the residual gate or a weight function is on."""
        return bool(self.steps().reweighting)

    def to_dict(self) -> dict:
        """The settings as a plain dict (field name -> value)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> RobustConfig:
        """Settings from a dict, e.g. parsed JSON. Missing fields keep their defaults; keys starting with
        '_' are comments and are skipped.

        Raises:
            ValueError if a key is not a field of RobustConfig or a value is not allowed.
        """
        known = {field.name for field in fields(cls)}
        settings = {key: value for key, value in values.items() if not key.startswith('_')}
        unknown = sorted(set(settings) - known)
        if unknown:
            raise ValueError(f'Unknown robust fit settings {unknown}. Allowed: {sorted(known)} '
                             '(keys starting with _ are comments).')
        return cls(**settings)

    def to_json(self, path: str | Path) -> Path:
        """Write the settings to a JSON file and return its path."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1) + '\n')
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> RobustConfig:
        """Read settings from a JSON file written by to_json (or by hand, with any subset of the fields)."""
        return cls.from_dict(json.loads(Path(path).read_text()))


def _is_number(value) -> bool:
    """True for int and float values, False for bool (which Python counts as int) and everything else."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)
