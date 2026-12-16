"""Selector 'design_rule': the rule from the design documents (IMPLEMENTATION_VERSIONS.md, v4).

If the leave-one-pose-out prediction of pass_mode (default 'interp') holds, that is its mean rotation error
is at most rotation_threshold_deg and its mean translation error at most translation_threshold_mm, use
pass_mode; otherwise fail_mode (default 'avg'). Without a score for pass_mode, fallback_mode.

The thresholds have no defaults on purpose: the design asks for them to come from a noise-only simulation
of the real setup (no skin artefact, so the spread of the B0_k is noise alone), never from evaluation data.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DesignRuleSelector:
    """Thresholds in deg and mm (required, > 0); mode names for pass, fail and no score."""

    rotation_threshold_deg: float
    translation_threshold_mm: float
    pass_mode: str = 'interp'
    fail_mode: str = 'avg'
    fallback_mode: str = 'avg'
    name: str = 'design_rule'

    def __post_init__(self) -> None:
        for label, value in (
            ('rotation_threshold_deg', self.rotation_threshold_deg),
            ('translation_threshold_mm', self.translation_threshold_mm),
        ):
            if value is None or not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(
                    f'design_rule needs {label} as a number above 0 (from a noise-only simulation), got {value!r}.'
                )

    def choose(self, scores: dict) -> str:
        score = scores.get(self.pass_mode)
        if score is None or score.n_predicted == 0:
            return self.fallback_mode
        holds = (
            score.rotation_deg <= self.rotation_threshold_deg and score.translation_mm <= self.translation_threshold_mm
        )
        return self.pass_mode if holds else self.fail_mode
