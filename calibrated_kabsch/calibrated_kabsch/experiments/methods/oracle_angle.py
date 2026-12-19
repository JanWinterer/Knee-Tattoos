"""Angle-space oracle floor (CALIB_ORACLE, a reference, never a result; M13): Kabsch's own flexion, varus and IE
errors minus the body's best curve over first-pass flexion (learning/angle_oracle.py). K 0, like kabsch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.experiments.methods.base import ALL_COLUMNS, EvalBody, Method, model_rows, no_fit
from calibrated_kabsch.learning.angle_oracle import DOFS, LABEL, angle_oracle_errors
from calibrated_kabsch.learning.angle_oracle import METHOD as NAME


def errors(state, body: EvalBody) -> pd.DataFrame:
    rows = model_rows(None, body.targets, NAME, 0)  # Kabsch rows: frames, flexions, flags ''
    fitted = angle_oracle_errors(body.targets)
    for dof in DOFS:
        rows[dof] = np.concatenate([fitted[m][dof] for m in rows['motion'].unique()])
    return rows[ALL_COLUMNS]


METHOD = Method(NAME, LABEL, no_fit, errors, oracle=True)
