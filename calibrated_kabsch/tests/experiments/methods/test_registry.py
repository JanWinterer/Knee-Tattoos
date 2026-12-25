import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.evaluation.error_table import error_stats
from calibrated_kabsch.experiments.evaluate import evaluate, kfold
from calibrated_kabsch.experiments.features import FEATURE_SETS, feature_set
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.methods.base import eval_body
from calibrated_kabsch.learning import fit_model
from calibrated_kabsch.learning.folds import add_hip, load_fold_data

NEED_BONES = [m for m in METHODS if m != 'oracle_angle']  # the angle oracle corrects angles only


def test_registry_ids_never_change():
    """The ids are in saved configs and results."""
    assert list(METHODS) == [
        'kabsch',
        'holds_only',
        'row_A',
        'row_B',
        'oracle_floor',
        'oracle_angle',
        'prior_spline',
        'prior_spline_untuned',
        'holds_hip',
        'prior_hip',
    ]
    assert [m for m, x in METHODS.items() if x.oracle] == ['oracle_floor', 'oracle_angle']
    assert [m for m, x in METHODS.items() if x.same_family] == ['row_B']


def test_only_knee_angle_is_built():
    assert feature_set('knee_angle').built
    assert set(FEATURE_SETS) == {'knee_angle', 'deformation', 'deformation_motion'}
    for name in ('deformation', 'deformation_motion'):
        with pytest.raises(ValueError, match='not built'):
            feature_set(name)
    with pytest.raises(ValueError, match='unknown'):
        feature_set('hip')


@pytest.fixture(scope='module')
def first_fold(tiny, tiny_hip):
    d = add_hip(load_fold_data(tiny), tiny_hip)
    return next(evaluate(kfold(d, (0, 1, 2))[:1], METHODS))


@pytest.mark.slow
@pytest.mark.parametrize('method', list(METHODS))
def test_every_method_returns_complete_estimates(first_fold, method):
    """What a new method must give: one Estimate per K and motion, with an error for every DOF it estimates, the bone
    poses the viewers draw, and a band sd only where it has a posterior."""
    ks = {0, 1, 2} if METHODS[method].fit.__name__ == 'fit' else {0}
    for result in first_fold.bodies:
        estimates = result.estimates[method]
        assert {e.holds for e in estimates} == ks and {e.method for e in estimates} == {method}
        for e in estimates:
            n = len(e.targets.frames)
            assert set(e.errors) == set(knee_angles.DOF) and all(len(v) == n for v in e.errors.values())
            assert np.isfinite(e.errors['flexion_deg']).mean() > 0.9 and e.out_of_band.shape == (n,)
            assert (e.bones is not None) == (method in NEED_BONES)
            assert bool(e.sd) == method.startswith(('row_', 'prior_'))
            assert len(e.table()) == n
    assert not first_fold.records['kabsch'] and (method in first_fold.fitted)


@pytest.mark.slow
def test_the_oracles_are_a_lower_bound_of_kabsch(first_fold):
    def rmse(result, method, dof):
        return error_stats(np.concatenate([e.errors[dof] for e in result.estimates[method]]))['rmse_abs']

    for result in first_fold.bodies:
        for dof in ('flexion_deg', 'varus_deg', 'ie_deg'):
            assert rmse(result, 'oracle_angle', dof) <= rmse(result, 'kabsch', dof) + 1e-9, dof
        assert not any(e.out_of_band.any() for e in result.estimates['oracle_floor'])


@pytest.mark.slow
def test_a_body_short_of_a_k_leaves_that_k_out(tiny):
    d = load_fold_data(tiny)
    body = eval_body(d, d.bodies[0], (0, 3, 4))  # the tiny bodies have 3 extra holds
    assert body.extra_holds == 3 and body.ks == (0, 3)


@pytest.mark.slow
def test_tuning_never_sees_the_test_bodies(tiny, monkeypatch):
    seen = []

    def spy(real):
        def wrapped(bodies, inner_fold, data, fit, *args, **kwargs):
            seen.append(set(bodies) | set(inner_fold) | set(data))
            return real(bodies, inner_fold, data, fit, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(fit_model, 'tune_prior', spy(fit_model.tune_prior))
    monkeypatch.setattr(fit_model, 'tune_prior_per_k', spy(fit_model.tune_prior_per_k))
    tested = []
    for result in evaluate(kfold(load_fold_data(tiny), (1,)), ('row_A', 'row_B', 'prior_spline')):
        calls, seen[:] = list(seen), []
        assert len(calls) == 2 + len(result.fold.test_families)
        assert not set().union(*calls) & set(result.fold.test_bodies)
        tested += result.fold.test_bodies
    assert sorted(tested) == load_fold_data(tiny).bodies  # and every body is tested once
