"""The errors the explorer page shows, computed from saved poses (knee_viz/viewers/estimates.py)."""

import explorer_files as ef
import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T, make_T
from knee_viz.viewers import estimates


def test_six_dof_errors_and_joint_centre_error_on_hand_made_poses():
    """A known tibia shift gives that DOF error only; a known femur shift moves the joint centre by it, in the true
    femur's axes; NaN frames stay NaN."""
    F = ef.motion_arrays('b1', 'exam')['exam__true__FEMUR'][:3]
    T = F @ ef.knees(np.array([5.0, 40.0, 80.0]), 2.0)
    shift = make_T(np.eye(3), [0.002, 0.0, 0.0])  # 2 mm along the femur's X axis, the first knee axis: lateral shift
    est = {'FEMUR': F, 'TIBIA': F @ shift @ inv_T(F) @ T}
    est['TIBIA'][2] = np.nan
    e = dict(zip(knee_angles.DOF, estimates.dof_errors({'FEMUR': F, 'TIBIA': T}, est, 'right'), strict=True))
    for dof, values in e.items():
        np.testing.assert_allclose(values[:2], 2.0 if dof == 'ml_mm' else 0.0, atol=1e-9)
        assert np.isnan(values[2])
    moved = F @ make_T(np.eye(3), [0.001, -0.003, 0.004])
    moved[1] = np.nan
    jc = estimates.joint_centre_error(F, moved)
    np.testing.assert_allclose(jc[:, [0, 2]].T, [[1.0, -3.0, 4.0]] * 2, atol=1e-9)
    assert np.isnan(jc[:, 1]).all()
