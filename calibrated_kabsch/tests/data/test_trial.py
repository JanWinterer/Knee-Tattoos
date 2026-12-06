"""Trial folder round trip (data/trial.py): a saved trial reproduces the in-memory one."""
import numpy as np

from calibrated_kabsch import pipeline
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.sim import scenario, synth


def test_roundtrip_with_truth_points_and_times(tmp_path):
    sim = scenario.simulate(n_per_segment=6)
    t = scenario.to_trial(sim)
    back = trial_io.load(trial_io.save(t, tmp_path / 'demo'))
    assert back.frames == t.frames and back.calib_frames == t.calib_frames and back.segment_map == t.segment_map
    assert back.source == t.source and back.notes == t.notes and back.side == t.side
    f = t.frames[100]
    assert set(back.markers[f]) == set(t.markers[f])                       # missing markers stay missing
    assert max(np.abs(back.markers[f][m] - p).max() for m, p in t.markers[f].items()) < 1e-9
    assert np.isclose(back.time_s(f), t.time_s(f))
    np.testing.assert_allclose(back.truth.T_FT, t.truth.T_FT)
    assert set(back.truth.points[f]) == set(t.truth.points[f])
    np.testing.assert_allclose(back.truth.knee_deg, t.truth.knee_deg)


def test_saved_trial_gives_the_same_run(tmp_path):
    t = synth.rigid_trial('varus_deg', noise_mm=0.5, n_frames=10)
    t.calib_snapshot = {m: p + 0.0 for m, p in t.markers[0].items()}
    back = trial_io.load(trial_io.save(t, tmp_path / 's'))
    a, b = pipeline.run(t).estimates, pipeline.run(back).estimates
    assert np.nanmax(np.abs(a['varus_deg'] - b['varus_deg'])) < 1e-5     # nanometre storage
    assert back.calib_snapshot.keys() == t.calib_snapshot.keys()
