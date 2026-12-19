"""Council per-DOF policy (MASTER_PLAN 1, the values in core/correction/calibration.py): which errors a DOF may be
reported with. REPORT: absolute errors. QUALIFY: absolute errors with a qualifier, plus change errors at matched
flexion. CHANGE_ONLY: change errors at matched flexion only. WITHHOLD: nothing."""

from __future__ import annotations

from calibrated_kabsch.core.correction.calibration import POLICY

REPORT, QUALIFY, CHANGE_ONLY, WITHHOLD = 'REPORT', 'QUALIFY', 'CHANGE_ONLY', 'WITHHOLD'
METRICS = {REPORT: ('absolute',), QUALIFY: ('absolute', 'change'), CHANGE_ONLY: ('change',), WITHHOLD: ()}


def policy_of(dof: str) -> str:
    """Policy of a DOF column ('varus_deg') or name ('varus')."""
    name = dof.rsplit('_', 1)[0] if dof.endswith(('_deg', '_mm')) else dof
    if name not in POLICY:
        raise KeyError(f'no policy for {dof!r}; known: {sorted(POLICY)}')
    return POLICY[name]


def allowed(dof: str, metric: str) -> bool:
    """True if the policy lets the DOF be reported with this metric ('absolute' or 'change')."""
    if metric not in ('absolute', 'change'):
        raise ValueError(f'unknown metric {metric!r}')
    return metric in METRICS[policy_of(dof)]


def change_dofs(dofs) -> list[str]:
    """The DOFs of dofs whose policy allows change errors, in order (varus, IE)."""
    return [d for d in dofs if allowed(d, 'change')]
