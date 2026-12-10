"""Settings of the multi-pose calibration in one flat dataclass (easy to save as JSON and set from the command
line), and the registries that turn them into objects. MultiPoseConfig.build_* are the only place where
names become objects:

    DISTANCES   distance name -> distances/      (used by 'nearest', 'weighted' and nearest-pose reporting)
    KERNELS     kernel name   -> kernels/        (used by 'weighted')
    MODES       mode name     -> modes/
    SELECTORS   selector name -> selectors/      (used by 'auto')

To add a variant: write its file in the matching folder and add one entry to the registry here (plus its
settings, if it has any, as fields of MultiPoseConfig). Code can also skip the config and hand objects to
MultiPoseCalibration.with_mode directly, for example in a test of a new idea.

Every default number (kernel bandwidth, inverse-distance power, weighted_dof scales) is an untuned starting
value. The design-rule thresholds have no default: they must come from a noise-only simulation.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.calibration.multi_pose.distances import (FlexionDistance, PointDisplacementDistance,
                                                                     RotationGeodesicDistance, WeightedDofDistance)
from calibrated_kabsch.core.calibration.multi_pose.kernels import GaussianKernel, InverseDistanceKernel
from calibrated_kabsch.core.calibration.multi_pose.leave_one_out import HELD_OUT_CHOICES
from calibrated_kabsch.core.calibration.multi_pose.modes import (AverageMode, InterpolatedMode, NearestMode,
                                                                 ReferenceMode, WeightedMode)
from calibrated_kabsch.core.calibration.multi_pose.selectors import (DesignRuleSelector, FixedSelector,
                                                                     LowestLooErrorSelector)
from calibrated_kabsch.core.calibration.multi_pose.selectors.lowest_loo_error import METRICS


@dataclass(frozen=True)
class BuildContext:
    """What building a distance may need from the calibration.

    side: 'right' or 'left'.
    tibia_points_m: (N, 3) the shank tattoos' calibration positions in the tibia frame, metres (for
        point_displacement).
    """
    side: str
    tibia_points_m: np.ndarray


DISTANCES = {
    'flexion': lambda config, context: FlexionDistance(context.side),
    'rotation_geodesic': lambda config, context: RotationGeodesicDistance(),
    'point_displacement': lambda config, context: PointDisplacementDistance(context.tibia_points_m),
    'weighted_dof': lambda config, context: WeightedDofDistance(context.side, dict(config.dof_scales)),
}
KERNELS = {
    'gaussian': lambda config: GaussianKernel(config.kernel_bandwidth),
    'inverse_distance': lambda config: InverseDistanceKernel(config.inverse_distance_power),
}
MODES = {
    'reference': lambda config, distance, kernel: ReferenceMode(config.reference_pose),
    'avg': lambda config, distance, kernel: AverageMode(),
    'nearest': lambda config, distance, kernel: NearestMode(distance),
    'weighted': lambda config, distance, kernel: WeightedMode(distance, kernel),
    'interp': lambda config, distance, kernel: InterpolatedMode(),
}
SELECTORS = {
    'fixed': lambda config: FixedSelector(config.fixed_mode),
    'lowest_loo_error': lambda config: LowestLooErrorSelector(tuple(config.selector_candidates), config.selector_metric,
                                                              config.fallback_mode),
    'design_rule': lambda config: DesignRuleSelector(config.design_rule_rotation_deg, config.design_rule_translation_mm,
                                                     config.design_rule_pass_mode, config.design_rule_fail_mode,
                                                     config.fallback_mode),
}
AUTO = 'auto'


@dataclass(frozen=True)
class MultiPoseConfig:
    """Settings of the multi-pose calibration.

    mode: one of MODES, or 'auto' (the selector picks one from the leave-one-pose-out scores).
    distance: one of DISTANCES; used by 'nearest' and 'weighted'.
    dof_scales: weighted_dof only: clinical value name -> scale in its units.
    kernel: one of KERNELS; used by 'weighted'.
    kernel_bandwidth: Gaussian bandwidth, in the units of the distance (deg for flexion and
        rotation_geodesic, mm for point_displacement, scale units for weighted_dof).
    inverse_distance_power: power of the inverse-distance kernel.
    selector: one of SELECTORS; used by 'auto'.
    selector_candidates: modes lowest_loo_error chooses from.
    selector_metric: 'translation_mm' or 'rotation_deg', for lowest_loo_error.
    design_rule_rotation_deg, design_rule_translation_mm: thresholds of design_rule (no default).
    design_rule_pass_mode, design_rule_fail_mode: what design_rule returns when the check holds / fails.
    fixed_mode: what the fixed selector returns.
    fallback_mode: what a selector returns when no candidate has a score.
    loo_held_out: 'inner' or 'all' (leave_one_out.py).
    reference_pose: index of the calibration pose P0 comes from (and the 'reference' mode uses).
    """
    mode: str = 'avg'
    distance: str = 'flexion'
    dof_scales: dict = field(default_factory=lambda: {'flexion_deg': 1.0})
    kernel: str = 'gaussian'
    kernel_bandwidth: float = 20.0
    inverse_distance_power: float = 2.0
    selector: str = 'lowest_loo_error'
    selector_candidates: tuple = ('avg', 'nearest', 'weighted', 'interp')
    selector_metric: str = 'translation_mm'
    design_rule_rotation_deg: float | None = None
    design_rule_translation_mm: float | None = None
    design_rule_pass_mode: str = 'interp'
    design_rule_fail_mode: str = 'avg'
    fixed_mode: str = 'avg'
    fallback_mode: str = 'avg'
    loo_held_out: str = 'inner'
    reference_pose: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'selector_candidates', tuple(self.selector_candidates))
        object.__setattr__(self, 'dof_scales', dict(self.dof_scales))
        _check_choice('mode', self.mode, tuple(MODES) + (AUTO,))
        _check_choice('distance', self.distance, tuple(DISTANCES))
        _check_choice('kernel', self.kernel, tuple(KERNELS))
        _check_choice('selector', self.selector, tuple(SELECTORS))
        _check_choice('selector_metric', self.selector_metric, METRICS)
        _check_choice('loo_held_out', self.loo_held_out, HELD_OUT_CHOICES)
        for name in ('design_rule_pass_mode', 'design_rule_fail_mode', 'fixed_mode', 'fallback_mode'):
            _check_choice(name, getattr(self, name), tuple(MODES))
        for candidate in self.selector_candidates:
            _check_choice('selector_candidates entry', candidate, tuple(MODES))
        if not self.selector_candidates:
            raise ValueError('selector_candidates needs at least one mode.')
        if not _is_number(self.kernel_bandwidth) or self.kernel_bandwidth <= 0:
            raise ValueError(f'kernel_bandwidth must be a number above 0, got {self.kernel_bandwidth!r}.')
        if not _is_number(self.inverse_distance_power) or self.inverse_distance_power < 0:
            raise ValueError(f'inverse_distance_power must be a number of 0 or more, got {self.inverse_distance_power!r}.')
        if isinstance(self.reference_pose, bool) or not isinstance(self.reference_pose, int) or self.reference_pose < 0:
            raise ValueError(f'reference_pose must be a whole number of 0 or more, got {self.reference_pose!r}.')
        WeightedDofDistance('right', self.dof_scales)  # checks the scales
        if self.mode == AUTO and self.selector == 'design_rule':
            self.build_selector()  # checks that the thresholds are given

    # --- building objects (the only place names become objects) -------------------------------------------------

    def build_distance(self, context: BuildContext):
        return DISTANCES[self.distance](self, context)

    def build_kernel(self):
        return KERNELS[self.kernel](self)

    def build_modes(self, context: BuildContext) -> dict:
        """Every mode in MODES, built with this configuration's distance and kernel."""
        distance, kernel = self.build_distance(context), self.build_kernel()
        return {name: factory(self, distance, kernel) for name, factory in MODES.items()}

    def build_selector(self):
        return SELECTORS[self.selector](self)

    # --- text and files -------------------------------------------------------------------------------------------

    def label(self) -> str:
        """Short description for run names and figures, e.g. 'weighted(flexion, gaussian 20)'."""
        parts = {'reference': f'reference(pose {self.reference_pose})', 'avg': 'avg', 'interp': 'interp(flexion)',
                 'nearest': f'nearest({self.distance})',
                 'weighted': f'weighted({self.distance}, {self._kernel_label()})',
                 AUTO: f'auto({self.selector})'}
        return parts[self.mode]

    def _kernel_label(self) -> str:
        if self.kernel == 'gaussian':
            return f'gaussian {self.kernel_bandwidth:g}'
        return f'inverse_distance p{self.inverse_distance_power:g}'

    def to_dict(self) -> dict:
        values = asdict(self)
        values['selector_candidates'] = list(self.selector_candidates)
        return values

    @classmethod
    def from_dict(cls, values: dict) -> MultiPoseConfig:
        """Settings from a dict (e.g. parsed JSON). Missing fields keep their defaults; keys starting with '_'
        are comments."""
        known = {item.name for item in fields(cls)}
        settings = {key: value for key, value in values.items() if not key.startswith('_')}
        unknown = sorted(set(settings) - known)
        if unknown:
            raise ValueError(f'Unknown multi-pose settings {unknown}. Allowed: {sorted(known)}.')
        return cls(**settings)

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1) + '\n')
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> MultiPoseConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _check_choice(name: str, value, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f'{name} must be one of {list(allowed)}, got {value!r}.')


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
