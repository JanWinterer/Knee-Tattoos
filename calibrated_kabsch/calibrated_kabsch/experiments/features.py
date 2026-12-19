"""Feature sets of the learned rows (M12 slot, E10 fills it). A feature set names what the population prior sees
per frame besides the bone twist targets. Only knee_angle is built: the first-pass flexion, the M8c input
(learning/features.py first_pass_flexion). The E10 sets are named so configs can refer to them, and refused."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSet:
    name: str
    label: str
    built: bool


FEATURE_SETS = {
    f.name: f
    for f in (
        FeatureSet('knee_angle', 'first-pass knee flexion only (the M8c prior input)', True),
        FeatureSet('deformation', 'knee flexion plus skin deformation of each cluster (E10, not built)', False),
        FeatureSet(
            'deformation_motion',
            'knee flexion plus skin deformation plus direction of motion (E10, not built)',
            False,
        ),
    )
}
DEFAULT_FEATURE_SET = 'knee_angle'


def feature_set(name: str) -> FeatureSet:
    """The built feature set of this name; refused when unknown or not built yet."""
    if name not in FEATURE_SETS:
        raise ValueError(f'unknown feature set {name!r}; known: {sorted(FEATURE_SETS)}')
    found = FEATURE_SETS[name]
    if not found.built:
        raise ValueError(f'feature set {name!r} is named for E10 but not built: {found.label}')
    return found
