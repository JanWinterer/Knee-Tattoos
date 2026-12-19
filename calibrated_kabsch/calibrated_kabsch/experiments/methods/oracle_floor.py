"""Oracle floor (CALIB_ORACLE, a reference, never a result): the body's own best flexion curve on its test motions,
fitted with truth (consistency.oracle_rows, learning/oracle_floor.py). K 0, like kabsch. The M13 columns come
from the same oracle curve; the M8c columns are oracle_rows' own bits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.experiments.methods.base import ALL_COLUMNS, COLUMNS, EvalBody, Method, no_fit, true_flexion
from calibrated_kabsch.learning.consistency import oracle_rows
from calibrated_kabsch.learning.oracle_floor import LABEL, oracle_floor
from calibrated_kabsch.learning.preview import knee_errors


def errors(state, body: EvalBody) -> pd.DataFrame:
    rows = oracle_rows(body.targets)[COLUMNS]
    model = oracle_floor(body.targets)
    ie, flex = [], []
    for motion, t in body.targets.items():
        if motion == HOLDS_MOTION:
            continue
        B = model.correct(t.K, t.flexion_deg)
        ie.append(knee_errors(inv_T(B['FEMUR']) @ B['TIBIA'], t)['ie_deg'])
        flex.append(true_flexion(t))
    nan = np.full(len(rows), np.nan)
    m13 = {'ie_deg': np.concatenate(ie), 'true_flexion_deg': np.concatenate(flex)}
    sd = {c: nan for c in ('sd_flexion_deg', 'sd_varus_deg', 'psd_flexion_deg', 'psd_varus_deg')}
    return rows.assign(**m13, **sd)[ALL_COLUMNS]


METHOD = Method('oracle_floor', LABEL, no_fit, errors, oracle=True)
