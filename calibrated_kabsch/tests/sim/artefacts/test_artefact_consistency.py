"""Population consistency of the slide families (sim/artefacts/base.py): 0 keeps the coefficients of
a family without the setting bit for bit, 1 gives every body the shared pattern scaled by its amount, in between a blend that
keeps the configured variance."""

import dataclasses
import hashlib

import numpy as np
import pytest

from calibrated_kabsch.sim.artefacts import nonuniform
from calibrated_kabsch.sim.artefacts.base import (
    AMOUNT_LOG_SD,
    CONSISTENCY,
    CONSISTENCY_LABEL,
    body_amount,
    consistency_weights,
    pattern_rng,
)
from calibrated_kabsch.sim.artefacts.registry import (
    FAMILIES,
    apply_skin,
    artefact_label,
    make_artefact,
    params_from_dict,
    params_record,
    skin_coefficients,
    skin_displacement,
)

BLENDING = sorted(name for name, family in FAMILIES.items() if family.kind == 'skin' and family.blend is not None)
OWN_ONLY = {'nonlinear_flexion': ('saturation_rad',), 'hysteresis': ('tau_s',), 'nonuniform': ('frequencies', 'phases')}
# sha256 (first 16 hex) of each family's default coefficients for body seeds 0 to 9, recorded at f50b21a,
# before population_consistency existed.
BEFORE_M8C = {
    'hip_driven': '77c2c20c86d91f0c',
    'hysteresis': 'caf795113f306cc0',
    'linear_rigid': '5354b6b02acc1633',
    'nonlinear_flexion': 'd007c6eb680b2b64',
    'nonuniform': '00d5d32ef9ce2881',
}
SEEDS = range(10)


def leaves(tree, skip=()):
    """The arrays of a coefficient tree in a fixed order (dict keys sorted), without the keys in skip."""
    if isinstance(tree, dict):
        for key in sorted(tree):
            if key not in skip:
                yield from leaves(tree[key], skip)
    elif isinstance(tree, tuple | list):
        for value in tree:
            yield from leaves(value, skip)
    else:
        yield np.asarray(tree, dtype=float)


def flat(tree, skip=()):
    return np.concatenate([leaf.ravel() for leaf in leaves(tree, skip)])


def with_consistency(name, consistency):
    return dataclasses.replace(FAMILIES[name].params(), **{CONSISTENCY: consistency})


def test_the_slide_families_blend_and_press_does_not():
    assert sorted(BEFORE_M8C) == BLENDING
    assert CONSISTENCY not in {f.name for f in dataclasses.fields(FAMILIES['press'].params)}


@pytest.mark.parametrize('name', BLENDING)
def test_zero_keeps_the_coefficients_of_before(name):
    digest = hashlib.sha256()
    for seed in SEEDS:
        for leaf in leaves(skin_coefficients(name, FAMILIES[name].params(), seed)):
            digest.update(leaf.tobytes())
    assert digest.hexdigest()[:16] == BEFORE_M8C[name]


@pytest.mark.parametrize('name', BLENDING)
def test_zero_leaves_the_record_as_before(name):
    params = FAMILIES[name].params()
    record = params_record(params)
    assert CONSISTENCY not in record  # so shard records and dataset hashes made earlier stay the same
    assert params_from_dict(name, record) == params
    assert artefact_label(params) == make_artefact(name, params, 1, 2).label
    assert CONSISTENCY_LABEL not in artefact_label(params)


@pytest.mark.parametrize('name', BLENDING)
def test_above_zero_is_recorded_and_labelled(name):
    params = with_consistency(name, 0.9)
    artefact = make_artefact(name, params, 1, 2)
    assert artefact.params[CONSISTENCY] == 0.9
    assert params_from_dict(name, artefact.params) == params
    assert artefact.label.endswith(f'; {CONSISTENCY_LABEL} 0.9')


@pytest.mark.parametrize('name', BLENDING)
@pytest.mark.parametrize('consistency', [-0.1, 1.1])
def test_out_of_range_refused(name, consistency):
    with pytest.raises(ValueError, match=CONSISTENCY):
        with_consistency(name, consistency)


@pytest.mark.parametrize('name', sorted(set(BLENDING) - {'nonuniform'}))
def test_at_one_every_body_shares_the_direction(name):
    """c = 1: the slide directions of every body are the shared pattern times the body's amount."""
    params = with_consistency(name, 1.0)
    shared = flat(FAMILIES[name].coefficients(params, pattern_rng(name)), OWN_ONLY.get(name, ()))
    amounts = []
    for seed in SEEDS:
        ours = flat(skin_coefficients(name, params, seed), OWN_ONLY.get(name, ()))
        np.testing.assert_allclose(ours, body_amount(seed) * shared, rtol=1e-12, atol=0)
        amounts.append(body_amount(seed))
    assert np.ptp(amounts) > 0.1  # bodies differ in amount only


@pytest.mark.parametrize('name', ['nonlinear_flexion', 'hysteresis'])
def test_shape_draws_stay_the_bodys_own(name):
    """The saturation angle and the time constant are not slide directions: the body keeps its own."""
    for seed in SEEDS:
        own = skin_coefficients(name, FAMILIES[name].params(), seed)
        blended = skin_coefficients(name, with_consistency(name, 0.9), seed)
        for segment in own:
            for key in OWN_ONLY[name]:
                assert blended[segment][key] == own[segment][key]


def test_nonuniform_blend_is_the_blended_field():
    params = nonuniform.Params()
    own = nonuniform.coefficients(params, np.random.default_rng(1))
    shared = nonuniform.coefficients(params, np.random.default_rng(2))
    points = np.random.default_rng(3).uniform(-0.2, 0.2, size=(50, 3))
    w_own, w_shared = consistency_weights(0.6, 1.3)
    blended = nonuniform.blend(own, shared, w_own, w_shared)
    for segment in own:
        expected = w_own * nonuniform.field(points, own[segment], 0.05) + w_shared * nonuniform.field(
            points, shared[segment], 0.05
        )
        np.testing.assert_allclose(nonuniform.field(points, blended[segment], 0.05), expected, atol=1e-12)


def test_nonuniform_at_one_every_body_has_the_shared_field():
    params = with_consistency('nonuniform', 1.0)
    shared = FAMILIES['nonuniform'].coefficients(params, pattern_rng('nonuniform'))
    points = np.random.default_rng(3).uniform(-0.2, 0.2, size=(50, 3))
    for seed in SEEDS:
        ours = skin_coefficients('nonuniform', params, seed)
        for segment in ours:
            np.testing.assert_allclose(
                nonuniform.field(points, ours[segment], 0.05),
                body_amount(seed) * nonuniform.field(points, shared[segment], 0.05),
                atol=1e-12,
            )


def test_body_amount():
    amounts = np.array([body_amount(seed) for seed in range(4000)])
    assert amounts.min() > 0
    assert body_amount(17) == body_amount(17)
    assert np.mean(amounts**2) == pytest.approx(1.0, abs=0.03)  # E[a^2] = 1
    assert np.mean(amounts) == pytest.approx(np.exp(-(AMOUNT_LOG_SD**2) / 2), abs=0.01)


@pytest.mark.parametrize('consistency', [0.0, 0.5, 0.9, 1.0])
def test_population_mean_and_spread(consistency):
    """linear_rigid over 2000 bodies: the mean is sqrt(c) E[a] times the shared pattern (about 0 at c = 0,
    so a prior has nothing to learn there); the mean square is (1 - c) sd^2 + c shared^2 (E[a^2] = 1), the
    configured sd^2 on average over pattern draws."""
    params = with_consistency('linear_rigid', consistency)
    draws = np.array([flat(skin_coefficients('linear_rigid', params, seed)) for seed in range(2000)])
    shared = flat(FAMILIES['linear_rigid'].coefficients(params, pattern_rng('linear_rigid')))
    expected_mean = np.sqrt(consistency) * np.exp(-(AMOUNT_LOG_SD**2) / 2) * shared
    sd = np.concatenate(
        [np.full(12, np.radians(params.rotation_deg_per_rad)), np.full(12, params.translation_mm_per_rad / 1e3)] * 2
    )  # (rotation (3, 4), translation (3, 4)) per segment
    assert np.all(np.abs(draws.mean(axis=0) - expected_mean) < 4 * sd / np.sqrt(2000))
    expected_square = (1 - consistency) + consistency * np.mean((shared / sd) ** 2)
    assert np.mean((draws / sd) ** 2) == pytest.approx(expected_square, rel=0.05)


def test_the_record_carries_it_into_the_shard(exam_motion):
    params = with_consistency('linear_rigid', 0.9)
    artefact = make_artefact('linear_rigid', params, 3964924996, shard_seed=7)
    np.testing.assert_array_equal(
        apply_skin(exam_motion, [artefact])['artefact_displacement'],
        skin_displacement('linear_rigid', params, exam_motion, 3964924996),
    )
    assert not np.array_equal(
        skin_displacement('linear_rigid', params, exam_motion, 3964924996),
        skin_displacement('linear_rigid', FAMILIES['linear_rigid'].params(), exam_motion, 3964924996),
    )
