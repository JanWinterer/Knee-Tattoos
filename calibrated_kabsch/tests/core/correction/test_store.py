"""Save and load of a fitted correction (core/correction/store.py): bit-identical predictions after a round trip,
refusals of an unknown format_version and of a config_hash mismatch."""

import dataclasses
import json

import numpy as np
import pytest

from calibrated_kabsch.core.correction import store
from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.correction.residual import ResidualPrior
from calibrated_kabsch.core.correction.se3 import se3_exp

SEGS = ('FEMUR', 'TIBIA')
ORDER = (90.0, 30.0, 60.0, 110.0, 15.0)
GRID = np.linspace(-10.0, 130.0, 141) + 0.1234567  # off-knot flexions, beyond the band at both ends


def model(seed: int, k: int, basis: FlexionBasis) -> CorrectionModel:
    rng = np.random.default_rng(seed)
    size = 6 * basis.size
    mean, cov, noise = {}, {}, {}
    for seg in SEGS:
        mean[seg] = rng.normal(0.0, 0.02, size)
        a = rng.normal(0.0, 0.01, (size, size))
        cov[seg] = a @ a.T
        noise[seg] = np.diag(rng.uniform(1e-6, 1e-5, 6))
    band = FlexionBand.of([rng.uniform(-3.0, 0.0), rng.uniform(100.0, 118.0)])
    return CorrectionModel(basis, mean, cov, noise, f'residual prior; K = {k}', band)


def fitted(per_dof: bool = True) -> store.FittedCorrection:
    basis = FlexionBasis((0.0, 25.0, 61.3, 90.0, 120.0))
    rng = np.random.default_rng(7)
    strengths = {
        k: (
            tuple(float(x) for x in rng.choice([0.0, 0.1, 10.0**0.5, 100.0], 6)) if per_dof else float(10.0**-0.5),
            tuple(float(x) for x in 10.0 ** rng.uniform(-1, 1, 6)) if per_dof else 1.0,
        )
        for k in range(6)
    }
    raw = ResidualPrior({k: model(k, k, basis) for k in range(6)}, 'row A: test', info={0: {'n_bodies': 3}})
    fit = {
        'method': 'test',
        'datasets': [{'name': 'x', 'config_hash': 'abc'}],
        'fold': 1,
        'hold_order_deg': list(ORDER),
    }
    gate = {'FEMUR': 1.2345678901234567, 'TIBIA': 0.9876543210987654}
    return store.FittedCorrection(
        raw.scaled_per_k(strengths), ORDER, fit, ('hip_driven', 'linear_rigid'), residual_gate_mm=gate
    )


def holds(k: int):
    """A test body's reference hold and K extra holds: first-pass flexions (K + 1,) and twists per segment."""
    rng = np.random.default_rng(100 + k)
    x = np.array([0.4, 88.9, 31.2, 59.0, 108.7, 16.1][: k + 1])
    return x, {seg: rng.normal(0.0, 0.03, (k + 1, 6)) for seg in SEGS}


def bone_poses(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    return {seg: se3_exp(rng.normal(0.0, 0.5, (n, 6))) for seg in SEGS}


@pytest.mark.parametrize('per_dof', [True, False])
def test_round_trip_predicts_bit_for_bit(tmp_path, per_dof):
    before = fitted(per_dof)
    after = store.load(store.save(before, tmp_path / 'model'))
    assert after.ks == before.ks and after.basis == before.basis and after.hold_order_deg == ORDER
    assert after.config_hash == before.config_hash and after.families == before.families
    assert after.labels == store.LABELS and after.prior.label == before.prior.label
    assert after.prior.per_k == before.prior.per_k
    K = bone_poses(len(GRID))
    for k in before.ks:
        a, b = before.prior.model(k), after.prior.model(k)
        assert a.band == b.band and a.label == b.label
        x, y = holds(k)
        pa, pb = before.prior.posterior(x, y, label='p'), after.prior.posterior(x, y, label='p')
        assert pa.band == pb.band
        for seg in SEGS:
            for m_a, m_b in ((a, b), (pa, pb)):
                mean_a, cov_a = m_a.predict(seg, GRID)
                mean_b, cov_b = m_b.predict(seg, GRID)
                assert np.array_equal(mean_a, mean_b) and np.array_equal(cov_a, cov_b)
        corrected_a, corrected_b = pa.correct(K, GRID), pb.correct(K, GRID)
        assert all(np.array_equal(corrected_a[s], corrected_b[s]) for s in SEGS)


def test_wrong_format_version_is_refused(tmp_path):
    folder = store.save(fitted(), tmp_path / 'model')
    record = json.loads((folder / store.MODEL_JSON).read_text())
    record['format_version'] = store.FORMAT_VERSION + 1
    (folder / store.MODEL_JSON).write_text(json.dumps(record))
    with pytest.raises(ValueError, match=r'format_version 4, this code reads format 3.*Refit'):
        store.load(folder)
    for old in (1, 2):  # M10 without the HIGH_RESIDUAL gate; M11 without the predictive noise
        record['format_version'] = old
        (folder / store.MODEL_JSON).write_text(json.dumps(record))
        with pytest.raises(ValueError, match=rf'format_version {old}, this code reads format 3.*Refit'):
            store.load(folder)


def test_npz_format_version_is_checked(tmp_path):
    folder = store.save(fitted(), tmp_path / 'model')
    with np.load(folder / store.MODEL_NPZ) as npz:
        arrays = {name: npz[name] for name in npz.files}
    arrays['format_version'] = np.array(0)
    np.savez(folder / store.MODEL_NPZ, **arrays)
    with pytest.raises(ValueError, match='model.npz: format_version 0'):
        store.load(folder)


def test_config_hash_mismatch_is_refused(tmp_path):
    folder = store.save(fitted(), tmp_path / 'model')
    record = json.loads((folder / store.MODEL_JSON).read_text())
    good = record['config_hash']
    with pytest.raises(ValueError, match='fitted with another configuration'):
        store.load(folder, expected_config_hash='0' * 40)
    assert store.load(folder, expected_config_hash=good).config_hash == good
    record['fit']['fold'] = 2  # edited by hand: the stored hash no longer matches
    (folder / store.MODEL_JSON).write_text(json.dumps(record))
    with pytest.raises(ValueError, match='is not the hash of its fit config'):
        store.load(folder)


def test_files_and_record(tmp_path):
    folder = store.save(fitted(), tmp_path / 'model')
    assert sorted(p.name for p in folder.iterdir()) == [store.MODEL_JSON, store.MODEL_NPZ]
    record = json.loads((folder / store.MODEL_JSON).read_text())
    for key in ('format_version', 'config_hash', 'fit', 'basis', 'hold_order_deg', 'families', 'labels', 'models'):
        assert key in record
    assert record['labels'] == ['SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY']
    assert record['basis']['knots_deg'] == [0.0, 25.0, 61.3, 90.0, 120.0]
    m0 = record['models']['0']
    assert len(m0['tau']) == 6 and m0['band']['kind'] == 'flexion_band' and m0['info'] == {'n_bodies': 3}
    gate = record['high_residual']
    assert gate['percentile'] == 99.0 and gate['rule'].startswith('ASSUMED rule: HIGH_RESIDUAL')
    assert store.load(folder).residual_gate_mm == fitted().residual_gate_mm  # exact round trip


def test_every_k_needs_a_strength():
    raw = fitted().prior
    unscaled = ResidualPrior(dict(raw.models), 'raw')
    with pytest.raises(ValueError, match='tau and noise scale for every K'):
        store.FittedCorrection(unscaled, ORDER, {'hold_order_deg': list(ORDER)}, ())


def test_predictive_noise_round_trips(tmp_path):
    """M13b: the noise of the predictive sd is saved and read back; a model without one reads back None."""
    var = {k: {'flexion_deg': np.full(2, 0.5 + k), 'varus_deg': np.array([0.0, 2.0])} for k in range(6)}
    noise = PredictiveNoise((0.0, 60.0, 120.0), var, 'test noise')
    before = dataclasses.replace(fitted(), noise=noise)
    after = store.load(store.save(before, tmp_path / 'with'))
    assert after.noise.edges_deg == noise.edges_deg and after.noise.label == 'test noise'
    assert all(np.array_equal(after.noise.var[k][d], var[k][d]) for k in var for d in var[k])
    assert store.load(store.save(fitted(), tmp_path / 'without')).noise is None
