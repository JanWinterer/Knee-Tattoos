"""The simulator hold source (data/holds.py) and the estimator path of the correction (core/correction/calibration.py)
against the M8c row A predictions (learning/predictions.py) on the stand-in fixture row_a_tiny.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY, CALIB_ORACLE.
"""

import numpy as np
import pytest
from conftest import ROW_A_KS

from calibrated_kabsch.core.correction.calibration import CALIB_ORACLE, calibrate_correction
from calibrated_kabsch.core.estimate import estimate_frame, estimate_sequence
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.holds import SimulatorHoldSource
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.consistency import load_fold_data
from calibrated_kabsch.learning.fit_model import fit_model

TOL = 1e-12


@pytest.mark.slow
def test_estimator_path_reproduces_row_a_predictions(row_a_tiny):
    folder, predictions = row_a_tiny
    d = load_fold_data(folder)
    fold = 1
    fitted = fit_model(folder, fold=fold, ks=ROW_A_KS)
    for body in fitted.fit['test_bodies']:
        arrays = np.load(predictions / f'{body}.npz')
        source = SimulatorHoldSource(d.trials[body][HOLDS_MOTION])
        holds = source.holds()
        assert holds[0].index == 0 and all(h.oracle for h in holds)
        trial = d.trials[body]['knee_bend']
        ok = np.array([s == 'OK' for s in d.targets[body]['knee_bend'].status])
        assert ok.sum() > 0.5 * len(ok)
        for k in ROW_A_KS:
            calib = calibrate_correction(source.calibration(), fitted, holds, source.segment_map, k=k)
            assert list(calib.holds_used) == [h.index for h in d.data[body].order[: k + 1]]  # the same holds
            results = [estimate_frame(trial.markers.get(f, {}), trial.segment_map, calib) for f in trial.frames]
            assert [r.status == 'OK' for r in results] == ok.tolist()
            for seg in SEGMENTS:
                expected = arrays[f'knee_bend__prior_A_{k}__{seg}'][ok]
                got = np.stack([r.B[seg] for r, keep in zip(results, ok, strict=True) if keep])
                assert np.max(np.abs(got - expected)) <= TOL, (body, k, seg)
            assert all(CALIB_ORACLE in r.calibration_info['flags'].split(';') for r in results if r.status == 'OK')
    # the results table carries the per-frame columns of the correction
    df = estimate_sequence(trial.markers, trial.segment_map, calib)
    for column in ('flexion_first_pass_deg', 'sd_flexion_deg', 'sd_varus_deg', 'policy_flexion', 'policy_ml', 'flags'):
        assert column in df.columns
    assert (df.loc[df['status'] == 'OK', 'sd_flexion_deg'] >= 0).all()


def test_a_trial_without_holds_is_refused():
    trial = Trial(name='x', markers={}, segment_map={}, side='right', fps=30.0, source='test')
    with pytest.raises(ValueError, match='needs truth and calib_poses'):
        SimulatorHoldSource(trial)
