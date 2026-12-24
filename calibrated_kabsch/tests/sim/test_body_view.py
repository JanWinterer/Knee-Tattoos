"""The viewer mesh of one dataset body (sim/body_view.py): made again as the shard was, the leg only, checked
against the shard's true tattoo points. Stand-in bodies here; SKEL bodies need the licensed models."""

import numpy as np
import pytest

from calibrated_kabsch.sim import body_view as bv
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict

TINY = {
    'name': 'tiny_view',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 2,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid', 'nonuniform']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.5,
    'split': {'test_fraction': 0},
}


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    config = config_from_dict(TINY)
    return config, gen.generate(config, tmp_path_factory.mktemp('view') / 'tiny', workers=1)


def test_remade_mesh_matches_the_shard_and_keeps_the_leg(tiny, tmp_path):
    config, folder = tiny
    ((arrays, record),) = bv.body_views(config, folder, 'standin_001', ['knee_bend'])
    assert record['check_max_abs_m'] <= bv.MESH_TOL_M and record['config_hash'] == config.config_hash
    P, V, _ = arrays['skin_verts'].shape
    assert len(arrays['frames']) == P and V == record['n_skin_vertices'] > 0
    assert arrays['skin_faces'].max() < V and len(arrays['tattoo_index']) == 8 and arrays['tattoo_index'].max() < V
    for bone in ('femur', 'tibia'):
        assert len(arrays[f'{bone}_verts']) > 0 and arrays[f'{bone}_faces'].max() < len(arrays[f'{bone}_verts'])
    assert arrays['true_B_F'].shape == (P, 4, 4) and np.allclose(arrays['T_world_cam'][3], [0, 0, 0, 1])


@pytest.mark.slow
def test_every_body_is_written_by_a_pool(tiny, tmp_path):
    config, folder = tiny
    bv.write_views(config, folder, ['standin_000', 'standin_001'], tmp_path, workers=2)
    names = {f'{body}__knee_bend.{end}' for body in ('standin_000', 'standin_001') for end in ('npz', 'json')}
    assert {p.name for p in tmp_path.iterdir()} == names


def test_refuses_another_config_or_an_unknown_shard(tiny):
    config, folder = tiny
    other = config_from_dict({**TINY, 'population_consistency': 0.9})
    with pytest.raises(ValueError, match='config hash'):
        next(bv.body_views(other, folder, 'standin_000'))
    with pytest.raises(ValueError, match='0 shards'):
        next(bv.body_views(config, folder, 'standin_007'))


WIDE_PLACEMENT = {  # wider than the strict rules (the stand-in leg is another shape), as in test_strict_layout
    'femur': {'sector_deg': [20, 120], 'toward': 'lateral', 'distance': [60, 200], 'distance_unit': 'mm'},
    'tibia': {'sector_deg': [0, 90], 'toward': 'medial', 'distance': [0.25, 0.75], 'distance_unit': 'tibia_length'},
    'min_spacing_mm': 15,
    'min_tattoos': 4,
}


def test_strict_layout_mesh_matches_the_shard(tmp_path):
    """A surface layout is re-chosen from every motion; its interpolated points equal the shard's."""
    config = config_from_dict({**TINY, 'name': 'tiny_strict_view', 'n_bodies': 1, 'placement': WIDE_PLACEMENT})
    folder = gen.generate(config, tmp_path / 'strict', workers=1)
    views = {record['motion']: (arrays, record) for arrays, record in bv.body_views(config, folder, 'standin_000')}
    assert list(views) == TINY['motions']  # every motion but the holds
    arrays, record = views['knee_bend']
    assert record['check_max_abs_m'] <= bv.MESH_TOL_M
    assert len(arrays['tattoo_index']) == 8 and arrays['tattoo_index'].max() < arrays['skin_verts'].shape[1]
