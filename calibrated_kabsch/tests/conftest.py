"""Shared fixtures. Run the tests from the repo root: .venv/bin/python -m pytest calibrated_kabsch/tests

skel_npz_path skips the test when no SKEL export exists in output/. It prefers SKEL's average body
(knee_bend_anim_<gender>_<side>.npz) over the population bodies (knee_bend_anim_<body>_<gender>_<side>.npz).
skel_models skips the test without torch, skel and the licensed SKEL models (it makes its own exports).
"""

import importlib.util
import re
from pathlib import Path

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


TINY = {
    'name': 'tiny',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
}


@pytest.fixture(scope='session')
def tiny_config() -> dict:
    """The config of the tiny dataset (a copy): 6 stand-in bodies, two mixes, knee_bend only."""
    return dict(TINY)


@pytest.fixture(scope='session')
def tiny(tmp_path_factory) -> Path:
    """Folder of the tiny dataset. Takes seconds to generate: mark its tests slow."""
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    return generate.generate(config_from_dict(TINY), tmp_path_factory.mktemp('data') / 'tiny', workers=1)


@pytest.fixture(scope='session')
def tiny_hip(tiny, tmp_path_factory) -> Path:
    """The tiny bodies and tattoos with the hip moved on its own."""
    from calibrated_kabsch.sim import generate
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    config = TINY | {'name': 'tiny_hip', 'motions': ['hip_holds', 'knee_hip'], 'layout_from': str(tiny)}
    return generate.generate(config_from_dict(config), tmp_path_factory.mktemp('data') / 'tiny_hip', workers=1)


@pytest.fixture(scope='session')
def tiny_ks() -> tuple[int, ...]:
    """The K of tiny_predictions; the tiny bodies have 3 extra holds."""
    return (0, 1, 2, 3)


@pytest.fixture(scope='session')
def tiny_predictions(tiny, tiny_ks, tmp_path_factory) -> tuple[Path, dict]:
    """(folder, index record) of the viewer predictions of every tiny body, each held out in its fold."""
    from calibrated_kabsch.experiments.viewer_predictions import write_predictions

    out = tmp_path_factory.mktemp('predictions')
    return out, write_predictions(tiny, out, ks=tiny_ks)
