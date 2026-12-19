"""Named robust fit settings, for convenience. Each preset is just a RobustConfig; every number not named
here keeps its (untuned) default. Users may ignore the presets and set the fields directly.
"""

from __future__ import annotations

from calibrated_kabsch.core.robust.config import RobustConfig

PRESETS: dict[str, RobustConfig] = {
    'off': RobustConfig(),
    'pregate_only': RobustConfig(use_distance_pregate=True),
    'residual_gate_only': RobustConfig(use_residual_gate=True),
    'huber_only': RobustConfig(weight_function='huber'),
    'tukey_only': RobustConfig(weight_function='tukey'),
    'gates_only': RobustConfig(use_distance_pregate=True, use_residual_gate=True),
    'full_huber': RobustConfig(use_distance_pregate=True, use_residual_gate=True, weight_function='huber'),
    'full_tukey': RobustConfig(use_distance_pregate=True, use_residual_gate=True, weight_function='tukey'),
}


def get_preset(name: str) -> RobustConfig:
    """The preset with this name.

    Raises:
        ValueError if there is no preset with this name.
    """
    if name not in PRESETS:
        raise ValueError(f'Unknown robust preset {name!r}. Choose one of: {", ".join(PRESETS)}.')
    return PRESETS[name]
