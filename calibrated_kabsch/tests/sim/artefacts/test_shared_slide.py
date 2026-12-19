"""The shared_slide switch of the four slide families (M12, E10 control 2)."""

import dataclasses

import numpy as np
import pytest
from artefact_helpers import standin_motion

from calibrated_kabsch.core.rigid_transforms import kabsch
from calibrated_kabsch.sim import motion_presets
from calibrated_kabsch.sim.artefacts import hip_driven, hysteresis, linear_rigid, nonlinear_flexion, nonuniform
from calibrated_kabsch.sim.artefacts.base import SHARED_SLIDE_LABEL, SkinMotion
from calibrated_kabsch.sim.artefacts.registry import artefact_label, params_record, skin_displacement
from calibrated_kabsch.sim.shards import tattoo_vertices
from calibrated_kabsch.sim.sta_field import SEGMENTS, anatomical_bone_frames

SLIDES = (linear_rigid, nonlinear_flexion, hip_driven, hysteresis)
SEED = 7


@pytest.fixture(scope='module')
def motion():
    """The exam preset on the stand-in with its skinned (not rigid) skin, and 6 tattoo sites per segment."""
    m = standin_motion(motion_presets.exam(fps=2.0), fps=2.0)
    return dataclasses.replace(m, sites=tattoo_vertices(m.npz, 6))


def in_bone(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(P, n, 3) world points into the bone frames (P, 4, 4)."""
    return np.einsum('pji,pnj->pni', T[:, :3, :3], points - T[:, None, :3, 3])


@pytest.mark.parametrize('family', SLIDES, ids=lambda f: f.FAMILY.name)
def test_off_by_default_and_out_of_the_records(family):
    params = family.Params()
    assert params.shared_slide is False
    assert 'shared_slide' not in params_record(params)
    assert SHARED_SLIDE_LABEL not in artefact_label(params)
    on = dataclasses.replace(params, shared_slide=True)
    assert params_record(on)['shared_slide'] is True and SHARED_SLIDE_LABEL in artefact_label(on)


def test_only_the_slide_families_have_the_switch():
    assert not hasattr(nonuniform.Params(), 'shared_slide')


@pytest.mark.parametrize('family', SLIDES, ids=lambda f: f.FAMILY.name)
def test_off_the_sites_change_nothing(family, motion):
    plain = SkinMotion(motion.npz, motion.table, motion.side, motion.fps)
    params = family.Params()
    a = skin_displacement(family.FAMILY.name, params, plain, SEED)
    b = skin_displacement(family.FAMILY.name, params, motion, SEED)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('family', SLIDES, ids=lambda f: f.FAMILY.name)
def test_on_every_site_of_a_segment_gets_the_same_rigid_slide(family, motion):
    """In each bone frame, the sites after the slide are one rigid motion of the sites before it, to rounding;
    off, the skin weights spread the slide and the cluster is not rigid (so the test can fail)."""
    name = family.FAMILY.name
    on = skin_displacement(name, dataclasses.replace(family.Params(), shared_slide=True), motion, SEED)
    off = skin_displacement(name, family.Params(), motion, SEED)
    frames = anatomical_bone_frames(motion.npz, 'right')
    skin = np.asarray(motion.npz['skin_verts_no_sta'], dtype=float)
    worst_on, worst_off = 0.0, 0.0
    for segment in SEGMENTS:
        sites, T = motion.sites[segment], frames[segment]
        before = in_bone(skin[:, sites], T)
        for disp, worst in ((on, 'on'), (off, 'off')):
            after = in_bone(skin[:, sites] + disp[:, sites], T)
            for p in range(len(T)):
                M = kabsch(before[p], after[p])
                R, t = M[:3, :3], M[:3, 3]
                residual = np.abs(before[p] @ R.T + t - after[p]).max()
                if worst == 'on':
                    worst_on = max(worst_on, residual)
                else:
                    worst_off = max(worst_off, residual)
    assert worst_on < 1e-9
    assert worst_off > 1e-6


def test_on_without_sites_is_refused(motion):
    plain = SkinMotion(motion.npz, motion.table, motion.side, motion.fps)
    with pytest.raises(ValueError, match='tattoo sites'):
        skin_displacement('linear_rigid', linear_rigid.Params(shared_slide=True), plain, SEED)
