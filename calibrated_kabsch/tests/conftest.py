"""Shared fixtures. Run the tests from the repo root: .venv/bin/python -m pytest calibrated_kabsch/tests

skel_npz_path skips the test when no SKEL export exists in output/. It prefers SKEL's average body
(knee_bend_anim_<gender>_<side>.npz) over the population bodies of M5 (knee_bend_anim_<body>_<gender>_<side>.npz).
skel_models skips the test without torch, skel and the licensed SKEL models (it makes its own exports).
"""

import importlib.util
import re

import numpy as np
import pytest

from calibrated_kabsch.paths import REPO

AVERAGE_BODY_EXPORT = re.compile(r'knee_bend_anim_(male|female)_(right|left)')


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def skel_npz_path():
    exports = sorted(
        REPO.glob('output/knee_bend/*.npz'), key=lambda p: (not AVERAGE_BODY_EXPORT.fullmatch(p.stem), p.name)
    )
    candidates = exports + sorted(REPO.glob('output/pelvis/pelvis_leg_anim_*.npz'))
    if not candidates:
        pytest.skip('no SKEL export in output/ (run run_knee_bend.py with the licensed SKEL models)')
    return candidates[0]


@pytest.fixture
def skel_models():
    has_models = all((REPO / 'models' / 'skel' / f'skel_{g}.pkl').exists() for g in ('male', 'female'))
    if not (has_models and all(importlib.util.find_spec(name) for name in ('torch', 'skel'))):
        pytest.skip('needs torch, skel and the licensed SKEL models in models/skel/')


ROW_A_TINY = {
    'name': 'tiny_row_a',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
}
ROW_A_KS = (0, 1, 2, 3)


@pytest.fixture(scope='session')
def row_a_tiny(tmp_path_factory):
    """(dataset folder, predictions folder) of a 6-body stand-in dataset: the M8c row A predictions of every body
    in its fold at K = ROW_A_KS (learning/predictions.py). Slow: mark its tests slow."""
    from calibrated_kabsch.learning import predictions
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    root = tmp_path_factory.mktemp('row_a')
    folder = generate.generate(config_from_dict(ROW_A_TINY), root / 'tiny', workers=1)
    predictions.write_predictions(folder, root / 'predictions', ks=ROW_A_KS)
    return folder, root / 'predictions'


TINY_EXP = {
    'name': 'tiny_exp',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
}


@pytest.fixture(scope='session')
def tiny_exp(tmp_path_factory):
    """Folder of a 6-body stand-in dataset (two mixes, knee_bend only) for the experiment tests (M12). About 5 s to
    generate: mark its tests slow."""
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    return generate.generate(config_from_dict(TINY_EXP), tmp_path_factory.mktemp('exp') / 'tiny_exp', workers=1)


@pytest.fixture(scope='session')
def tiny_exp_config() -> dict:
    """The tiny_exp dataset config (a copy). A fixture, as `from conftest import` resolves to whichever conftest
    module was imported first in a full run."""
    return dict(TINY_EXP)
