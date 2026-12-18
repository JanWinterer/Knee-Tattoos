"""The correction model (core/correction/model.py): design layout, predict, correct."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel, design
from calibrated_kabsch.core.correction.se3 import se3_exp
from calibrated_kabsch.core.rigid_transforms import make_T

BASIS = FlexionBasis()
P = BASIS.size


def model_with(W: dict[str, np.ndarray], cov_scale: float = 0.0) -> CorrectionModel:
    size = N_COMPONENTS * P
    return CorrectionModel(
        BASIS,
        {seg: w.ravel() for seg, w in W.items()},
        {seg: cov_scale * np.eye(size) for seg in W},
        {seg: 1e-6 * np.eye(N_COMPONENTS) for seg in W},
        'test',
    )


def test_design_is_component_major():
    rng = np.random.default_rng(0)
    phi, W = rng.random((5, P)), rng.normal(size=(N_COMPONENTS, P))
    np.testing.assert_allclose((design(phi) @ W.ravel()).reshape(5, N_COMPONENTS), phi @ W.T)


def test_predict_mean_and_between_body_spread():
    rng = np.random.default_rng(1)
    W = rng.normal(scale=0.01, size=(N_COMPONENTS, P))
    model = model_with({'FEMUR': W}, cov_scale=4e-4)
    x = np.array([0.0, 37.0, 90.0])
    mean, cov = model.predict('FEMUR', x)
    phi = BASIS(x)
    np.testing.assert_allclose(mean, phi @ W.T)
    # independent coefficients of variance s: each component's variance is s |phi|^2, no cross terms
    np.testing.assert_allclose(cov, 4e-4 * (phi**2).sum(axis=1)[:, None, None] * np.eye(N_COMPONENTS))


def test_correct_composes_the_twist_on_the_right():
    rng = np.random.default_rng(2)
    W = {seg: rng.normal(scale=0.02, size=(N_COMPONENTS, P)) for seg in ('FEMUR', 'TIBIA')}
    model = model_with(W)
    x = np.array([10.0, 60.0])
    K = {seg: np.stack([make_T(np.eye(3), [0.1 * i, 0.0, 0.5]) for i in range(2)]) for seg in W}
    out = model.correct(K, x)
    for seg in W:
        np.testing.assert_allclose(out[seg], K[seg] @ se3_exp(BASIS(x) @ W[seg].T))


def test_nan_flexion_gives_a_nan_pose():
    model = model_with({'FEMUR': np.zeros((N_COMPONENTS, P))})
    out = model.correct({'FEMUR': np.stack([np.eye(4)] * 2)}, [np.nan, 30.0])['FEMUR']
    assert np.isnan(out[0]).all() and np.allclose(out[1], np.eye(4))


def test_refuses_wrong_shapes():
    with pytest.raises(ValueError, match='shapes'):
        CorrectionModel(BASIS, {'FEMUR': np.zeros(5)}, {'FEMUR': np.eye(5)}, {'FEMUR': np.eye(6)}, 'bad')
