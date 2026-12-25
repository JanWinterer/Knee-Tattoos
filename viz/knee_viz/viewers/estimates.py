"""The saved estimates of one body as errors: six DOFs and the knee joint centre, from the poses in the viewer files
(python -m calibrated_kabsch viewer-files), and the RMSE tables made of them.

Flexion and varus errors are checked against the saved ones. The knee joint centre is the origin of the femur frame (the
SKEL knee joint at pose 0, carried by the femur); its error is where the estimated femur puts it minus where the true
femur does, in the true femur's axes (X right, Y anterior, Z proximal), mm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS

# The methods shown, the main one last; its uncertainty band is drawn. color: a colour of static/explorer/explorer.css
METHODS = [
    {'id': 'kabsch', 'name': 'Kabsch', 'color': '--kabsch', 'about': 'rigid fit to the tattoos, no correction'},
    {'id': 'holds_only', 'name': 'Holds only', 'color': '--holds', 'about': 'lines between the calibration holds'},
    {
        'id': 'row_A',
        'name': 'Prior + holds',
        'color': '--prior',
        'about': 'prior from other bodies, updated by the holds',
    },
]
SAVED_AS = {'kabsch': 'kabsch', 'holds_only': 'holds_only', 'row_A': 'prior_A'}  # method id -> name in the viewer files
DOFS = [
    {'id': 'flexion_deg', 'name': 'Flexion', 'unit': '°'},
    {'id': 'varus_deg', 'name': 'Varus', 'unit': '°'},
    {'id': 'ie_deg', 'name': 'Internal rotation', 'unit': '°'},
    {'id': 'ml_mm', 'name': 'Lateral shift', 'unit': 'mm'},
    {'id': 'ap_mm', 'name': 'Anterior drawer', 'unit': 'mm'},
    {'id': 'pd_mm', 'name': 'Distraction', 'unit': 'mm'},
    {'id': 'jc_mm', 'name': 'Joint centre distance', 'unit': 'mm'},
]
SAVED_CHECK_DEG = 1e-6


def dof_errors(true: dict, est: dict, side: str) -> np.ndarray:
    """(6, P) estimated minus true value of each DOF (deg, mm) from (P, 4, 4) bone poses; NaN stays NaN."""
    e = knee_angles.decompose(inv_T(est['FEMUR']) @ est['TIBIA'], side)
    t = knee_angles.decompose(inv_T(true['FEMUR']) @ true['TIBIA'], side)
    return np.stack([e[dof] - t[dof] for dof in knee_angles.DOF])


def joint_centre_error(true_femur: np.ndarray, est_femur: np.ndarray) -> np.ndarray:
    """(3, P) mm: the knee joint centre placed by the estimated femur minus by the true one, in the true femur's axes."""
    return (inv_T(true_femur) @ est_femur)[:, :3, 3].T * 1000.0


def runs_of(record: dict, ks: list[int]) -> list[tuple[str, int]]:
    """(method id, K) of every estimate the page shows for a body: Kabsch, then the others per K."""
    with_holds = [m['id'] for m in METHODS if m['id'] != 'kabsch']
    runs = [(m, k) for k in ks for m in with_holds if saved_name(m, k) in record['methods']]
    return [('kabsch', 0), *runs]


def saved_name(method: str, k: int) -> str:
    return SAVED_AS[method] if method == 'kabsch' else f'{SAVED_AS[method]}_{k}'


def motion_errors(pred: dict, motion: str, name: str, true: dict, side: str) -> np.ndarray:
    """(9, P) the six DOF errors and the joint centre error of one estimate, checked against the saved errors."""
    est = {seg: pred[f'{motion}__{name}__{seg}'] for seg in SEGMENTS}
    six = dof_errors(true, est, side)
    for row, saved in ((0, 'flexion_err_deg'), (1, 'varus_err_deg')):
        if not np.allclose(six[row], pred[f'{motion}__{name}__{saved}'], rtol=0, atol=SAVED_CHECK_DEG, equal_nan=True):
            raise ValueError(f'{motion} {name}: the recomputed {saved} differs from the saved one')
    return np.concatenate([six, joint_centre_error(true['FEMUR'], est['FEMUR'])])


def error_rows(body: str, runs: list, errors: np.ndarray) -> list[dict]:
    """Per run and DOF: the squared error sum and the number of frames of one body, all motions."""
    rows = []
    for (method, k), e in zip(runs, errors, strict=True):
        seven = [*e[:6], np.linalg.norm(e[6:], axis=0)]
        for dof, values in zip(DOFS, seven, strict=True):
            v = values[np.isfinite(values)]
            source = {'body': body, 'method': method, 'holds': k, 'dof': dof['id']}
            rows.append({**source, 'sq': float(np.sum(v**2)), 'n': len(v)})
    return rows


def vs_k_table(rows: list[dict]) -> pd.DataFrame:
    """RMSE per method, K and DOF: body 'all' (every frame of every body pooled), then each body."""
    each = pd.DataFrame(rows)
    pooled = each.groupby(['method', 'holds', 'dof'], sort=False)[['sq', 'n']].sum().reset_index().assign(body='all')
    table = pd.concat([pooled, each], ignore_index=True)
    return table.assign(rmse=np.sqrt(table['sq'] / table['n']))[['body', 'method', 'holds', 'dof', 'rmse', 'n']]
