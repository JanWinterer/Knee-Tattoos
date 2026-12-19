"""Oracle floor (CALIB_ORACLE, a reference, never a result): the body's own best flexion curve on its test motions,
fitted with truth (consistency.oracle_rows, learning/oracle_floor.py). K 0, like kabsch."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import COLUMNS, EvalBody, Method, no_fit
from calibrated_kabsch.learning.consistency import oracle_rows
from calibrated_kabsch.learning.oracle_floor import LABEL


def errors(state, body: EvalBody):
    return oracle_rows(body.targets)[COLUMNS]


METHOD = Method('oracle_floor', LABEL, no_fit, errors, oracle=True)
