"""The learning viewer in headless Chrome (M14 step 1): switching bodies must not leave the previous knee behind.

The page's #selftest switches median, worst, median and records the scene's mesh count and the renderer's live
geometries after each switch. A hand-made payload (no dataset): a tetrahedron per bone, a small skin, 4 and 6
tattoos. Skips without Chrome.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from browser import dump_dom, element_json

from calibrated_kabsch.evaluation.policy import policy_of
from knee_viz.viewers import learning, page
from knee_viz.viewers.payload import b64, flat12, rounded

N = 5  # frames
KS = [0, 1, 2]
TETRA = (
    np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]]),
    np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]),
)


def poses(offset: float) -> np.ndarray:
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, 1, 3] = offset
    return T


def toy_body(body_id: str, n_markers: int, rank: int) -> dict:
    """One body in the shape of learning.body_payload, small enough to read."""
    skin = np.random.default_rng(rank).normal(0, 0.05, (N, 6, 3))
    markers = np.random.default_rng(rank + 10).normal(0, 0.05, (N, n_markers, 3))
    truth = {'FEMUR': poses(0.2), 'TIBIA': poses(-0.2)}
    names = ['kabsch', *(f'{m}_{k}' for k in KS for m in ('holds_only', 'prior_A'))]
    err = rounded(np.linspace(-1, 1, N), 3)
    return {
        'body_id': body_id,
        'which': {'rank': rank, 'of': 2, 'holds_only_median_abs_deg': 0.5, 'prior_A_median_abs_deg': 0.4},
        'family': 'linear_rigid',
        'mix': 'linear_rigid',
        'fold': 0,
        'motion': 'exam',
        'side': 'right',
        'n': N,
        'true_flexion': rounded(np.linspace(0, 40, N), 2),
        'holds': [{'nominal_deg': 0.0, 'true_flexion_deg': 0.0}, {'nominal_deg': 30.0, 'true_flexion_deg': 30.0}],
        'near_holds': {str(k): [0] for k in KS},
        'tau_per_k': {},
        'skin': {'nv': 6, 'pos': b64(skin, np.float32), 'faces': b64(np.array([[0, 1, 2], [3, 4, 5]]), np.uint32)},
        'markers': {
            'n': n_markers,
            'pos': b64(markers, np.float32),
            'seg': ['FEMUR' if n < n_markers // 2 else 'TIBIA' for n in range(n_markers)],
        },
        'bones': {seg: {'pos': b64(TETRA[0], np.float32), 'faces': b64(TETRA[1], np.uint32)} for seg in truth},
        'truth': {seg: flat12(T) for seg, T in truth.items()},
        'poses': {n: {f'x{m}': {seg: flat12(T) for seg, T in truth.items()} for m in learning.MAGNIFY} for n in names},
        'errors': {
            n: {
                **{dof: err for dof in learning.DOFS},
                'jc': {'x': err, 'y': err, 'z': err},
                'jc_dist': err,
                'flagged': [],
            }
            for n in names
        },
        'mesh_check_max_abs_m': 0.0,
    }


def toy_payload() -> dict:
    return {
        'banner': learning.BANNER,
        'label': 'synthetic toy payload',
        'population_consistency': None,
        'dataset': 'toy',
        'config_hash': '0' * 40,
        'holds': KS,
        'rank_holds': 1,
        'ranking': 'toy',
        'methods': learning.METHODS,
        'magnify': list(learning.MAGNIFY),
        'hold_near_deg': learning.HOLD_NEAR_DEG,
        'policy': {dof: policy_of(dof) for dof in learning.DOFS},
        'joint_centre_policy': learning.JOINT_CENTRE_POLICY,
        'diagnostic': learning.DIAGNOSTIC,
        'bodies': {'median': toy_body('toy_median', 4, 1), 'worst': toy_body('toy_worst', 6, 2)},
    }


@pytest.fixture(scope='module')
def selftest(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp('learning_browser')
    html = page.write_page(root / 'learning.html', learning.TEMPLATE, learning.VARIABLE, toy_payload())
    return element_json(dump_dom(html, 'selftest', root / 'profile'), 'selftest')


def test_switching_bodies_keeps_the_scene_and_the_gpu_buffers_constant(selftest):
    steps = selftest['switches']
    assert [s['body'] for s in steps] == ['median', 'worst', 'median']
    # one skin, one sphere per tattoo, 4 methods x 2 bones; nothing of the previous body left
    assert [s['meshes'] for s in steps] == [1 + 4 + 8, 1 + 6 + 8, 1 + 4 + 8]
    # skin, marker sphere, femur, tibia: the previous body's buffers were freed
    assert [s['geometries'] for s in steps] == [4, 4, 4]


def test_six_dof_and_joint_centre_panels_carry_their_council_badge(selftest):
    """M14 decision b: flexion REPORT, varus QUALIFY, IE CHANGE ONLY, translations and joint centre WITHHOLD."""
    badges = {p['id']: p['badge'] for p in selftest['panels']}
    assert badges == {
        'flexion': 'REPORT',
        'varus': 'QUALIFY',
        'ie': 'CHANGE ONLY',
        **{k: 'WITHHOLD' for k in ('ml', 'ap', 'pd', 'jcx', 'jcy', 'jcz', 'jcd')},
    }
    assert all(p['lines'] == 3 for p in selftest['panels'])  # Kabsch, holds only, prior plus holds
    assert selftest['table_rows'] == 7  # six DOF and the joint centre distance


def test_default_k_is_2_without_k_in_the_address(selftest):
    """#selftest has no k=: the page starts at K = 2 (before M14, a missing k read as K = 0)."""
    assert selftest['k'] == 2


def test_camera_presets_method_toggles_and_png_export(selftest):
    """M14 step 4: four presets at their distances from the knee, a Show button hides a method in the scene and the
    panels and stays in step with the legend checkbox, the current view exports as a PNG data URL."""
    offsets = {'oblique': (1.3, 0.2, 1.3), 'front': (0, 0.15, 1.9), 'side': (1.9, 0.15, 0), 'close': (0.33, 0.08, 0.48)}
    assert selftest['views'] == {v: pytest.approx(math.hypot(*o), abs=1e-3) for v, o in offsets.items()}
    assert selftest['toggled'] == {'checkbox': False, 'pressed': 'false', 'bone': False, 'lines': 2}
    assert selftest['png']['type'] == 'data:image/png;base64,' and selftest['png']['length'] > 1000
