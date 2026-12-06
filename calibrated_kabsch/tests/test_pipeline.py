"""pipeline.run: calibration methods, the error split, and the estimator never seeing truth."""
import numpy as np
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.sim import scenario, synth


def test_synth_zero_noise_is_exact():
    r = pipeline.run(synth.rigid_trial('all', 0.0, n_frames=8))
    assert (r.estimates['status'] == 'OK').all()
    assert np.abs(r.errors['total'][list(knee_angles.DOF)].to_numpy()).max() < 1e-6
    assert r.label.startswith('TRACKING-ONLY')


def test_split_adds_up_and_no_drift_means_no_estimation_error():
    sim = scenario.simulate(drift=False, n_per_segment=8)
    r = pipeline.run(scenario.to_trial(sim))
    e = r.errors
    assert set(e) == {'estimation', 'tracking', 'total'}
    assert np.nanmax(np.abs(e['estimation'][list(knee_angles.DOF)].to_numpy())) < 1e-6
    for k in knee_angles.DOF:
        np.testing.assert_allclose(e['estimation'][k] + e['tracking'][k], e['total'][k], atol=1e-9)


def test_clean_points_seen_uses_only_tracked_tattoos():
    t = scenario.to_trial(scenario.simulate(n_per_segment=8))
    seen = pipeline.clean_points(t, 'seen')
    allp = pipeline.clean_points(t, 'all')
    f = t.frames[150]
    assert set(seen[f]) == set(t.markers[f]) and set(allp[f]) == set(t.truth.points[f])
    with pytest.raises(ValueError):
        pipeline.clean_points(t, 'some')


def test_estimator_gets_no_truth(monkeypatch):
    """The estimator is called with points, segment map, calibration and config only."""
    seen_args = []
    real = pipeline.estimate_frame

    def spy(*args, **kwargs):
        seen_args.append(args + tuple(kwargs.values()))
        return real(*args, **kwargs)
    monkeypatch.setattr(pipeline, 'estimate_frame', spy)
    pipeline.run(synth.rigid_trial('flexion_deg', 0.0, n_frames=3))
    from calibrated_kabsch.data.trial import Trial, Truth
    assert not any(isinstance(a, (Trial, Truth)) for args in seen_args for a in args)


def test_oracle_needs_truth():
    t = synth.rigid_trial('flexion_deg', 0.0, n_frames=3)
    t.truth = None
    with pytest.raises(ValueError, match='needs truth'):
        pipeline.run(t)


def test_run_folder(tmp_path):
    r = pipeline.run(synth.rigid_trial('ap_mm', 0.0, n_frames=5), pipeline.RunConfig(estimator=EstimatorConfig()))
    out = pipeline.write(r, tmp_path / 'run')
    import json
    meta = json.loads((out / 'run.json').read_text())
    assert meta['calibration']['method'] == 'oracle' and meta['config']['estimator']['fitter'] == 'kabsch'
    for f in ('calib.json', 'estimates.csv', 'errors_total.csv', 'summary.csv'):
        assert (out / f).exists()
