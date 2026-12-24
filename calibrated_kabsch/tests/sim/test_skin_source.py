"""Skin sources (M12, E10 control 1): bone_fixed carries every vertex rigidly with its bone."""

import dataclasses
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / 'artefacts'))
from artefact_helpers import standin_motion  # noqa: E402

from calibrated_kabsch.data import dataset  # noqa: E402
from calibrated_kabsch.data.dataset import SHARDS_DIR  # noqa: E402
from calibrated_kabsch.sim import generate as gen  # noqa: E402
from calibrated_kabsch.sim import motion_presets  # noqa: E402
from calibrated_kabsch.sim.artefacts import linear_rigid  # noqa: E402
from calibrated_kabsch.sim.artefacts.base import SHARED_SLIDE_LABEL  # noqa: E402
from calibrated_kabsch.sim.artefacts.registry import skin_displacement  # noqa: E402
from calibrated_kabsch.sim.dataset_config import config_from_dict  # noqa: E402
from calibrated_kabsch.sim.shards import tattoo_vertices  # noqa: E402
from calibrated_kabsch.sim.skin_source import BONE_FIXED_LABEL, body_rest, bone_fixed_npz  # noqa: E402
from calibrated_kabsch.sim.sta_field import SEGMENTS, anatomical_bone_frames  # noqa: E402


@pytest.fixture(scope='module')
def moved():
    """The exam preset on the skinned stand-in, its sites, and the bone_fixed npz."""
    m = standin_motion(motion_presets.exam(fps=2.0), fps=2.0)
    sites = tattoo_vertices(m.npz, 6)
    fixed = bone_fixed_npz(m.npz, body_rest(m.npz, sites))
    return dataclasses.replace(m, sites=sites), fixed


def in_bone(points, T):
    return np.einsum('pji,pnj->pni', T[:, :3, :3], points - T[:, None, :3, 3])


def pair_distances(points):
    """(P, n, 3) -> (P, n(n-1)/2) distances between every pair of points."""
    i, j = np.array(list(itertools.combinations(range(points.shape[1]), 2))).T
    return np.linalg.norm(points[:, i] - points[:, j], axis=-1)


def test_bone_fixed_vertices_keep_their_rest_position_in_their_bone(moved):
    m, fixed = moved
    frames = anatomical_bone_frames(fixed, 'right')
    skin = fixed['skin_verts_no_sta']
    assert np.allclose(skin[0], m.npz['skin_verts_no_sta'][0], atol=1e-12)
    for segment in SEGMENTS:
        local = in_bone(skin[:, m.sites[segment]], frames[segment])
        assert np.abs(local - local[0]).max() < 1e-12
        skinned = in_bone(np.asarray(m.npz['skin_verts_no_sta'])[:, m.sites[segment]], frames[segment])
        assert np.abs(skinned - skinned[0]).max() > 1e-4  # the skinned stand-in does deform there
    for key in m.npz:
        if key != 'skin_verts_no_sta':
            assert np.array_equal(np.asarray(fixed[key]), np.asarray(m.npz[key])), key


def test_bone_fixed_with_a_shared_slide_keeps_each_cluster_rigid(moved):
    m, fixed = moved
    motion = dataclasses.replace(m, npz=fixed)
    disp = skin_displacement('linear_rigid', linear_rigid.Params(shared_slide=True), motion, 3)
    skin = fixed['skin_verts_no_sta'] + disp
    for segment in SEGMENTS:
        d = pair_distances(skin[:, m.sites[segment]])
        assert np.abs(d - d[0]).max() < 1e-12
        assert np.abs(disp[:, m.sites[segment]]).max() > 1e-3  # the slide is there


TINY = {
    'name': 'tiny_bone_fixed',
    'label': 'synthetic: stand-in bodies; ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 2,
    'motions': ['exam'],
    'mixes': [['linear_rigid'], ['hysteresis']],
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0.0},
}


def test_config_keys_and_labels():
    plain = config_from_dict(TINY)
    assert 'skin_source' not in plain.to_dict()
    assert all('shared_slide' not in p for p in plain.to_dict()['params'].values())
    assert config_from_dict({**TINY, 'shared_slide': False}).config_hash == plain.config_hash
    control = config_from_dict({**TINY, 'skin_source': 'bone_fixed', 'shared_slide': True})
    record = control.to_dict()
    assert record['skin_source'] == 'bone_fixed'
    assert all(p['shared_slide'] is True for p in record['params'].values())
    label = control.shard_label(('linear_rigid',))
    assert BONE_FIXED_LABEL in label and SHARED_SLIDE_LABEL in label
    with pytest.raises(ValueError, match='skin_source'):
        config_from_dict({**TINY, 'skin_source': 'osso'})
    with pytest.raises(ValueError, match='no slide family'):
        config_from_dict({**TINY, 'mixes': [['press']], 'shared_slide': True})


def test_committed_dataset_configs_record_neither_switch():
    """Existing data stays byte-identical: no committed config sets the M12 keys, so their records and hashes are
    as before (the smoke dataset was also regenerated before and after the change: 0 files differ, PROGRESS M12)."""
    from calibrated_kabsch.data.io import read_config
    from calibrated_kabsch.paths import DATASET_CONFIGS

    for path in sorted(DATASET_CONFIGS.glob('*.json')):
        raw = read_config(path)
        if raw.get('skin_source', 'skel') != 'skel' or raw.get('shared_slide'):
            continue  # the E10 control configs
        record = config_from_dict(raw).to_dict()
        assert 'skin_source' not in record, path
        assert all('shared_slide' not in p for p in record['params'].values()), path


@pytest.mark.slow
def test_generated_bone_fixed_shared_slide_dataset_has_rigid_true_clusters(tmp_path):
    """Through generate: in every shard of the control, each segment's true tattoo cluster keeps its shape."""
    config = config_from_dict({**TINY, 'skin_source': 'bone_fixed', 'shared_slide': True})
    folder = gen.generate(config, tmp_path / 'tiny', workers=1)
    rows = dataset.read_manifest(folder).shards
    assert len(rows) == 4
    for file in rows['file']:
        trial = dataset.trial_from_shard(dataset.read_shard(folder / SHARDS_DIR / file))
        for segment in SEGMENTS:
            ids = [k for k, (s, _) in trial.segment_map.items() if s == segment]
            frames = sorted(trial.truth.points)
            pts = np.array([[trial.truth.points[f][k] for k in ids] for f in frames])
            d = pair_distances(pts)
            assert np.abs(d - d[0]).max() < 1e-9, (file, segment)
