"""Frame-level noise estimate (learning/noise.py, M13b): per K, DOF and band, mean squared error minus mean
posterior variance, floored at 0; an empty band takes the pooled value. Synthetic, TRACKING-ONLY."""

import numpy as np
import pytest

from calibrated_kabsch.learning.fit_model import fit_all_families
from calibrated_kabsch.learning.folds import load_fold_data
from calibrated_kabsch.learning.holds import holds_only
from calibrated_kabsch.learning.noise import band_table, holds_only_noise, model_frames

EDGES = (0.0, 10.0, 20.0, 30.0)


def frames(flexion, flex_err, flex_var, varus_err, varus_var) -> dict:
    return {
        'flexion': np.array(flexion, dtype=float),
        'flexion_deg': np.array(flex_err, dtype=float),
        'flexion_deg_post_var': np.array(flex_var, dtype=float),
        'varus_deg': np.array(varus_err, dtype=float),
        'varus_deg_post_var': np.array(varus_var, dtype=float),
    }


def test_band_table_by_hand():
    # band 0: errors 1, 3 (mse 5), post var 1 -> 4; band 1: error 1, post var 4 -> floored at 0; band 2 empty:
    # pooled over the finite frames: mse (1 + 9 + 1) / 3 - post var (1 + 1 + 4) / 3 = 5 / 3; NaN error left out
    a = frames([1.0, 5.0, 15.0, 2.0], [1.0, 3.0, 1.0, np.nan], [1.0, 1.0, 4.0, 1.0], [0, 0, 0, 0], [0, 0, 0, 0])
    b = frames([np.nan], [100.0], [0.0], [100.0], [0.0])  # no flexion: left out
    n = band_table({1: [a, b]}, 'test', EDGES)
    assert n.var[1]['flexion_deg'] == pytest.approx([4.0, 0.0, 5.0 / 3.0])
    assert n.var[1]['varus_deg'] == pytest.approx([0.0, 0.0, 0.0])
    assert n.info['n_frames']['1'] == [2, 1, 0]
    assert n.info['mse_deg2']['1']['flexion_deg'][:2] == pytest.approx([5.0, 1.0])


@pytest.mark.slow
def test_prior_and_holds_only_noise_on_the_tiny_dataset(tiny, tiny_ks):
    d = load_fold_data(tiny)
    train = [b for b in d.bodies if d.fold_of[b] != 0]
    _, n = fit_all_families(d, train, 'test', tiny_ks)
    assert n.ks == list(tiny_ks)
    for k in n.ks:
        for dof in ('flexion_deg', 'varus_deg'):
            mse = np.array(n.info['mse_deg2'][str(k)][dof])
            post = np.array(n.info['mean_post_var_deg2'][str(k)][dof])
            has = np.array(n.info['n_frames'][str(k)]) > 0
            assert np.allclose(n.var[k][dof][has], np.maximum(mse[has] - post[has], 0.0))
            assert (post[has] > 0).all()
    h = holds_only_noise(d, train, tiny_ks)
    k = tiny_ks[-1]
    pooled = [model_frames(holds_only(d.orders[b][: k + 1], 'x'), d.targets[b], False) for b in train]
    f = np.concatenate([p['flexion'] for p in pooled])
    e = np.concatenate([p['flexion_deg'] for p in pooled])
    band = (f >= 30.0) & (f < 45.0) & np.isfinite(e)
    assert h.var[k]['flexion_deg'][2] == pytest.approx(np.mean(e[band] ** 2))
