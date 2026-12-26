"""The second skin model (sim/fitted_skin.py) on a small stand-in: what stays of SKEL's skin movement, the size of the
slides, and that the original model, its records and the truth do not notice it."""

import numpy as np
import pytest

from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.skel import true_bone_frames
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import body_view, skin_cover
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict, load_dataset_config
from calibrated_kabsch.sim.fitted_skin import (
    FITTED_SKIN,
    FITTED_SKIN_LABEL,
    KNEE_BLEND,
    FittedBodySkin,
    FittedSkin,
    body_skin,
)
from calibrated_kabsch.sim.skin_cover import BodyCover

COVER = {'rest_mm': 5, 'min_mm': 3, 'thigh_slide_mm': 25, 'shank_slide_mm': 15, 'spread_mm': 30}
TINY = {
    'name': 'tiny_fitted',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 1,
    'motions': ['knee_bend'],
    'hold_flexions_deg': [0, 60],
    'mixes': [['hysteresis', 'linear_rigid', 'nonuniform']],
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0},
    skin_cover.SKIN_COVER: COVER,
}
SEED = 7
PLACEMENTS = ('c00', 'close', 'high', 'very_high', 'spread')


@pytest.fixture(scope='module')
def bend():
    """The 6-DOF npz of a stand-in body bending its knee, frame 0 at rest."""
    config = config_from_dict(TINY)
    body = gen.population_body(config.generator, config.population_seed, 0, config.betas_std)
    return list(gen.moved_body(config, body, ''))[1][1]


def on_bone(npz, segment: int) -> np.ndarray:
    """(P, V, 3) the skin in the coordinates of the femur (0) or the tibia (1)."""
    T = true_bone_frames(npz, str(npz['side']))[segment]
    return np.einsum('pji,pvj->pvi', T[:, :3, :3], np.asarray(npz['skin_verts_no_sta']) - T[:, None, :3, 3])


def model(npz, **settings) -> FittedBodySkin:
    return FittedBodySkin(skin_cover.SkinCover(**COVER), FittedSkin(**settings), npz, SEED)


def test_everything_kept_is_the_original_model(bend):
    same = {'thigh_follow': (1, 1, 1), 'shank_follow': (1, 1, 1), 'thigh_slide': (1, 1), 'shank_slide': (1, 1)}
    fitted, original = model(bend, **same), BodyCover(skin_cover.SkinCover(**COVER), bend)
    skin = original.at_rest(bend)
    np.testing.assert_allclose(fitted.at_rest(bend)['skin_verts_no_sta'], skin['skin_verts_no_sta'], atol=1e-12)
    moved = np.random.default_rng(0).normal(scale=0.004, size=skin['skin_verts'].shape)
    np.testing.assert_allclose(fitted.slide(skin, 'linear_rigid', moved), original.slide(skin, 'linear_rigid', moved))


def test_each_direction_keeps_its_share_on_each_bone(bend):
    """Every vertex on one bone only, and skin that moves 10, 20 and 30 mm on its bone after the rest pose."""
    follows = (0.0, 0.5, 1.0), (0.3, 0.0, 0.2)
    shank = np.asarray(bend['skin_w_tibia_chain']) > 0.5
    skin = np.array(bend['skin_verts_no_sta'], dtype=float)
    for T, own in zip(true_bone_frames(bend, str(bend['side'])), (~shank, shank), strict=True):
        assert own.any()
        skin[1:, own] += (T[1:, :3, :3] @ [0.01, 0.02, 0.03])[:, None]
    npz = {**bend, 'skin_verts_no_sta': skin, 'skin_w_tibia_chain': shank.astype(float)}
    fitted = model(npz, thigh_follow=follows[0], shank_follow=follows[1])
    before, after = BodyCover.at_rest(fitted, npz), fitted.at_rest(npz)
    np.testing.assert_allclose(after['skin_verts_no_sta'][0], before['skin_verts_no_sta'][0], atol=1e-12)
    for segment, (own, follow) in enumerate(zip((~shank, shank), follows, strict=True)):
        was, now = (on_bone(x, segment)[:, own] for x in (before, after))
        assert np.abs(was - was[:1])[1:].mean(axis=(0, 1)).min() > 0.005  # it moves in every direction
        np.testing.assert_allclose(now - now[:1], np.array(follow) * (was - was[:1]), atol=1e-12)
    assert {k for k in npz if after[k] is not npz[k]} == {'skin_verts', 'skin_verts_no_sta'}


def test_skin_with_a_small_share_of_the_other_bone_is_scaled_in_full(bend):
    """SKEL gives thigh skin well above the knee a few per cent of the shank, and through them it moves on the thigh. The
    scaling must reach this skin too: the tattoos sit there."""
    fitted = model(bend, thigh_follow=(0.0, 0.0, 1.0), shank_follow=(0.36, 0.4, 0.0))
    before, after = BodyCover.at_rest(fitted, bend), fitted.at_rest(bend)
    share, (low, high) = np.asarray(bend['skin_w_tibia_chain'], dtype=float), KNEE_BLEND
    groups = ((share > 0.01) & (share < low), (share < 0.99) & (share > high))
    for segment, (own, follow) in enumerate(zip(groups, ((0.0, 0.0, 1.0), (0.36, 0.4, 0.0)), strict=True)):
        was, now = (on_bone(x, segment)[:, own] for x in (before, after))
        assert own.sum() > 3 and np.abs(was - was[:1]).max() > 0.002
        np.testing.assert_allclose(now - now[:1], np.array(follow) * (was - was[:1]), atol=1e-12)


def test_slide_sizes_are_the_bodys_own_and_inside_the_range():
    fitted = FittedSkin()
    sizes = np.array([fitted.slide_sizes(seed) for seed in range(40)])
    assert fitted.slide_sizes(3) == fitted.slide_sizes(3)
    for column, (low, high) in zip(sizes.T, (fitted.thigh_slide, fitted.shank_slide), strict=True):
        assert low <= column.min() < low + 0.2 * (high - low) and high - 0.2 * (high - low) < column.max() <= high
    np.testing.assert_allclose(sizes[:, 0] - 1.0, 2.0 * (sizes[:, 1] - 1.0))  # one draw for both bones


def test_the_slide_with_the_knee_speed_is_small_and_limited(bend):
    fitted = model(bend, speed_slide=0.17, speed_slide_max_mm=2.0)
    along = np.zeros_like(np.asarray(bend['skin_verts_no_sta']))
    along[1:, :, 1] = 0.003  # along the leg
    along[2:, :, 1] = 0.5
    size = np.linalg.norm(fitted.slide(bend, 'hysteresis', along), axis=-1)
    assert not size[0].any()
    assert size[1].max() <= 0.17 * 0.003 + 1e-12 and size[2:].max() <= 0.002 + 1e-12
    assert np.linalg.norm(fitted.slide(bend, 'linear_rigid', along), axis=-1)[1].max() > 0.0025


def test_settings_are_checked_and_absent_ones_leave_the_records_alone():
    plain, fitted = config_from_dict(TINY), config_from_dict({**TINY, FITTED_SKIN: {}})
    assert FITTED_SKIN not in plain.to_dict() and FITTED_SKIN_LABEL not in plain.shard_label(plain.mixes[0])
    assert fitted.to_dict()[FITTED_SKIN] == FittedSkin().to_dict() and fitted.config_hash != plain.config_hash
    assert FITTED_SKIN_LABEL in fitted.shard_label(fitted.mixes[0])
    for wrong, match in (
        ({'thigh_follow': [1, 1]}, '3 numbers'),
        ({'shank_follow': [1, -1, 0]}, '0 or more'),
        ({'thigh_slide': [2, 1]}, 'smaller number first'),
        ({'speed_slide_max_mm': 0}, 'above 0'),
    ):
        with pytest.raises(ValueError, match=match):
            config_from_dict({**TINY, FITTED_SKIN: wrong})
    with pytest.raises(ValueError, match='needs skin_cover'):
        config_from_dict({k: v for k, v in TINY.items() if k != skin_cover.SKIN_COVER} | {FITTED_SKIN: {}})


def test_the_config_picks_the_model(bend):
    cover = skin_cover.SkinCover(**COVER)
    assert body_skin(None, None, bend, SEED) is None
    assert type(body_skin(cover, None, bend, SEED)) is BodyCover
    assert type(body_skin(cover, FittedSkin(), bend, SEED)) is FittedBodySkin


def test_the_fitted_datasets_differ_from_the_original_ones_in_the_skin_model_only():
    def config(name):
        return load_dataset_config(REPO / 'configs' / 'datasets' / f'skel_pop32_{name}.json').to_dict()

    pairs = [(f'covered_{p}', f'fitted_{p}') for p in (*PLACEMENTS, 'sta_off')]
    pairs += [(f'hip_{p}', f'fitted_hip_{p}') for p in PLACEMENTS]
    model_of = config('fitted_c00')[FITTED_SKIN]
    for original, fitted in pairs:
        a, b = config(original), config(fitted)
        assert b.pop(FITTED_SKIN) == model_of and FITTED_SKIN not in a
        differ = {key for key in a if a[key] != b[key]} - {'layout_from'}
        assert differ == {'name', 'label', 'mixes'}, original
        assert FITTED_SKIN_LABEL in b['label'] and FITTED_SKIN_LABEL not in a['label']
        assert [m for m in b['mixes'] if m not in a['mixes']] == [['hysteresis', 'linear_rigid', *a['mixes'][3][1:]]]


@pytest.mark.slow
def test_fitted_dataset_keeps_the_truth_and_the_tattoo_spots(tmp_path):
    shards = {}
    for name, extra in (('original', {}), ('fitted', {FITTED_SKIN: {}})):
        config = config_from_dict({**TINY, 'name': name, **extra})
        folder = gen.generate(config, tmp_path / name, workers=1)
        shards[name] = body_view.motion_shard(folder, dataset.read_manifest(folder).shards, 'standin_000', 'knee_bend')
        assert len(list(body_view.body_views(config, folder, 'standin_000'))) == 1  # it checks the mesh with the shard
    original, fitted = shards['original'], shards['fitted']
    trials = [dataset.trial_from_shard(s) for s in (original, fitted)]
    assert trials[0].extras['tattoo_vertices'] == trials[1].extras['tattoo_vertices']
    np.testing.assert_array_equal(original['B_F'], fitted['B_F'])
    np.testing.assert_array_equal(original['B_T'], fitted['B_T'])
    assert not np.allclose(original['true_points'], fitted['true_points'])
