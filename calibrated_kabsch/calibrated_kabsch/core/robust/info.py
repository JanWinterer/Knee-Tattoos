"""What the robust fit did for one segment in one frame: RobustFitInfo."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RobustFitInfo:
    """Details of one robust fit.

    status: 'OK', 'TOO_FEW_AFTER_GATE' (fewer than min_markers tattoos kept a non-zero weight) or
        'COLLINEAR_AFTER_GATE' (the kept tattoos lie almost on a line).
    parts_run: names of the steps that ran, in order, e.g. ('distance_pregate', 'residual_gate', 'huber').
    weights: marker id -> final weight in [0, 1]. 0 means the tattoo did not count in the final fit.
    rejected_ids: ids with final weight 0, for any reason.
    dropped_by: step name -> ids that step gave weight 0 (before-fit steps: once; reweighting steps: in the
        last iteration). A tattoo can appear under more than one step. Steps that dropped nothing are absent.
    iterations: reweighting iterations run after the first fit (0 when the loop is not needed).
    converged: True when the pose change fell below the tolerance, or when no loop was needed; False when
        the loop stopped at max_iterations or because too few tattoos were kept.
    scale_mm: robust scale of the residuals in the last iteration, mm (NaN when the loop did not run).
    rms_kept_mm: rms residual of the tattoos with non-zero final weight, mm (NaN on failure).
    """

    status: str = 'OK'
    parts_run: tuple[str, ...] = ()
    weights: dict[int, float] = field(default_factory=dict)
    rejected_ids: tuple[int, ...] = ()
    dropped_by: dict[str, tuple[int, ...]] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True
    scale_mm: float = float('nan')
    rms_kept_mm: float = float('nan')

    @property
    def pregate_rejected_ids(self) -> tuple[int, ...]:
        """Ids dropped by the distance pre-gate."""
        return self.dropped_by.get('distance_pregate', ())

    @property
    def residual_gate_rejected_ids(self) -> tuple[int, ...]:
        """Ids dropped by the residual gate in the last iteration."""
        return self.dropped_by.get('residual_gate', ())
