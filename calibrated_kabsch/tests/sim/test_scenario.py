"""Demo scenario tests: without skin drift the estimate is exact, the foot stays on the table during the
heel slide, and every frame has enough visible tattoos.
"""

import numpy as np

from calibrated_kabsch.core import calibration as calibrate
from calibrated_kabsch.core import estimate
from calibrated_kabsch.core import rigid_transforms as se3
from calibrated_kabsch.evaluation import metrics as evaluate
from calibrated_kabsch.sim import scenario


def test_no_drift_true_points_are_exact():
    sim = scenario.simulate(drift=False)
    T_C_W = se3.inv_T(sim.T_W_C)
    B_F, B_T = T_C_W @ sim.B_F_W, T_C_W @ sim.B_T_W
    calib = calibrate.calibrate_oracle(sim.true_C[0], sim.segment_map, B_F[0], B_T[0], 'right', 0)
    df = estimate.estimate_sequence(sim.true_C, sim.segment_map, calib)
    err = evaluate.pose_errors(estimate.T_from_df(df), sim.motion.T_FT, 'right')
    assert err['geodesic_deg'].max() < 1e-6 and err['trans_mm'].max() < 1e-6


def test_heel_slide_keeps_foot_down():
    m = scenario.surgical_motion()
    _, B_T = scenario.leg_poses(m)
    ankle_z = np.array([se3.apply_T(B, [0, 0, -scenario.TIBIA_LEN])[2] for B in B_T])
    assert np.ptp(ankle_z) < 0.03


def test_tracking_sees_enough_tattoos():
    sim = scenario.simulate()
    for frame in sim.tracked_C.values():
        assert sum(i < 200 for i in frame) >= 3 and sum(i >= 200 for i in frame) >= 3


def test_phase_spans_cover_the_phases_in_order():
    """(name, start, end) per phase of the motion; end is the last frame's time plus 1/30 s."""
    motion = scenario.surgical_motion()
    spans = scenario.phase_spans(motion)
    assert [name for name, _, _ in spans] == [phase[0] for phase in scenario.PHASES]
    for k, (_, start, end) in enumerate(spans):
        times = motion.t[motion.phase == k]
        assert start == times[0] and end == times[-1] + 1 / 30
    assert all(spans[k][2] <= spans[k + 1][1] + 1e-9 for k in range(len(spans) - 1))
