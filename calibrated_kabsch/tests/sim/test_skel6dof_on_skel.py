"""The 6-DOF generator on a real SKEL export. Skipped when there is none.

Make one with the licensed SKEL models (docs/SKEL_6DOF.md):
    python run_knee_bend.py male right --motion exam --sta configs/sta_default.json
"""

import numpy as np
import pytest

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import bone_indices, gender_of, true_T_FT
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.skel6dof import TIBIA_CHAIN_BONES

EXACT = 1e-6  # deg and mm


@pytest.fixture
def skel6dof_skel_path():
    candidates = [
        path for path in sorted(REPO.glob('output/skel6dof/skel6dof_*.npz')) if gender_of(path) in ('male', 'female')
    ]
    if not candidates:
        pytest.skip(
            'no SKEL 6-DOF file in output/skel6dof/ (needs the licensed SKEL models: '
            'python run_knee_bend.py male right --motion exam --sta configs/sta_default.json)'
        )
    return candidates[0]


def test_truth_is_exact_on_skel(skel6dof_skel_path):
    npz = io.load_npz(skel6dof_skel_path)
    side = str(npz['side'])
    knee_values = knee_angles.decompose(true_T_FT(npz, side), side)
    for k, column in enumerate(npz['dof_columns']):
        assert np.abs(knee_values[str(column)] - npz['dof_true'][:, k]).max() < EXACT, column


def test_only_the_tibia_chain_moved_on_skel(skel6dof_skel_path):
    """Compared with the SKEL export it was made from: femur and the rest of the body as SKEL made them."""
    npz = io.load_npz(skel6dof_skel_path)
    source = REPO / str(npz['source_npz'])
    if not source.exists():
        pytest.skip(f'the source export {source} is not on this machine')
    export = io.load_npz(source)
    side = str(npz['side'])
    femur_index, _ = bone_indices(side)
    other_bones = [b for b in range(export['joints'].shape[1]) if b not in TIBIA_CHAIN_BONES[side]]
    # float32 SKEL rotations were projected onto exact rotations: they may differ by float32 rounding
    assert np.abs(npz['joints'][:, other_bones] - export['joints'][:, other_bones]).max() == 0
    assert np.abs(npz['bone_transforms'][:, femur_index] - export['bone_transforms'][:, femur_index]).max() < 1e-6
    untouched_skin = export['skin_w_tibia_chain'] == 0
    assert np.array_equal(npz['skin_verts_no_sta'][:, untouched_skin], export['skin_verts'][:, untouched_skin])
