"""The whole procedure: against the methods package, from every kind of source, and with mistakes in the measurements."""

import json
from dataclasses import replace

import numpy as np
import pytest
from from_dataset import recording_of
from scipy.spatial.transform import Rotation

from calibrated_kabsch import paths
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.folds import load_fold_data
from calibrated_kabsch.learning.holds import holds_only
from wand_calibration.procedure import ProcedureError, load, procedure_from_dict
from wand_calibration.recording import Recording, Scan, Touch
from wand_calibration.run import DOF, calibrate, pose_angles, run, sweep
from wand_calibration.sources import files, record

ROUNDED = 1e-3  # deg or mm: tables hold coordinates to 0.1 micrometre
ELSEWHERE = make_T(Rotation.from_rotvec([0.4, 1.1, -0.6]).as_matrix(), [1.5, -0.7, 2.0])


@pytest.mark.slow
@pytest.mark.parametrize('dataset', ['skel_pop32_fitted_c00', 'skel_pop32_covered_c00'])
def test_same_as_holds_only_on_all_bodies(dataset):
    """Bone poses measured exactly: today's holds-only results, on every body."""
    if not (paths.DATASETS / dataset).is_dir():
        pytest.skip(f'needs the dataset {dataset}')
    data, procedure = load_fold_data(paths.DATASETS / dataset), procedure_from_dict({})
    assert len(data.bodies) == 32
    for body in data.bodies:
        trials, targets = data.trials[body], data.targets[body]['random']
        for k in (0, 1, 2, 5):
            order = data.orders[body][: k + 1]
            result = calibrate(
                procedure, recording_of(trials[HOLDS_MOTION], trials['random'], [h.frames for h in order])
            )
            ok = np.isfinite(targets.flexion_deg)
            old = holds_only(order, '').correct({s: K[ok] for s, K in targets.K.items()}, targets.flexion_deg[ok])
            values = knee_angles.decompose(inv_T(old['FEMUR']) @ old['TIBIA'], result.base.side)
            for d in DOF:
                np.testing.assert_allclose(result.values['calibrated'][d][ok], values[d], atol=1e-8)


def test_holds_make_it_better(standin):
    bend = {'poses': [{}, {'knee': 80}, {'knee': 20}], 'seconds_per_move': 0.8}  # the hip follows, as in the holds
    many = run(standin(holds=[0, 20, 40, 60, 80], tracking=bend)).rmse()
    one = run(standin(holds=[0], tracking=bend)).rmse()
    assert one['tattoos'] == pytest.approx(one['calibrated'], abs=0.2)  # one hold: a constant, near zero
    for d in ('ie_deg', 'pd_mm'):
        assert many['calibrated'][d] < 0.5 * many['tattoos'][d]


@pytest.mark.parametrize('kind', ['csv', 'tsv', 'json', 'npz'])
def test_files_give_the_same_result_as_the_leg_they_were_written_from(standin, tmp_path, kind):
    procedure = standin(holds=[0, 40, 85], wand={'miss_mm': 1})
    first = run(procedure)
    second = run(load(files.write(procedure, first.recording, tmp_path, kind)))
    for d in DOF:
        np.testing.assert_allclose(second.values['calibrated'][d], first.values['calibrated'][d], atol=ROUNDED)
        assert second.rmse()['calibrated'][d] == pytest.approx(first.rmse()['calibrated'][d], abs=ROUNDED)


def test_without_a_scan_the_angles_count_from_the_reference_hold(standin, tmp_path):
    """The bones move the same, only the angle at the reference hold is no longer known."""
    bent = [10, {'knee': 40, 'varus': 2}, 85]
    scan, alone = run(standin(holds=bent)), run(standin(holds=bent, frames='landmarks'))
    assert scan.holds[0].measured['knee'] == pytest.approx(10, abs=0.01)
    assert alone.holds[0].measured['knee'] == pytest.approx(0, abs=1e-6)
    for a, b in zip(scan.holds, alone.holds, strict=True):
        for s in a.bones:
            np.testing.assert_allclose(b.bones[s] @ inv_T(alone.holds[0].bones[s]), a.bones[s] @ inv_T(scan.holds[0].bones[s]), atol=1e-6)  # fmt: skip
        assert max(b.truth_mm.values()) < 1e-3
    for d in DOF:
        assert alone.rmse()['calibrated'][d] == pytest.approx(scan.rmse()['calibrated'][d], abs=0.3)
    again = run(load(files.write(alone.procedure, alone.recording, tmp_path)))  # the touches are all it needs
    assert not again.recording.scans and not (tmp_path / 'scan.csv').exists()
    np.testing.assert_allclose(again.values['calibrated']['varus_deg'], alone.values['calibrated']['varus_deg'], atol=ROUNDED)  # fmt: skip


def test_a_scan_without_its_surface(standin):
    """The marked places alone are enough; the surface only makes up for a hand that slips."""
    recording = record(standin())
    bare = {s: Scan(scan.points) for s, scan in recording.scans.items()}
    result, expected = calibrate(standin(), replace(recording, scans=bare)), calibrate(standin(), recording)
    np.testing.assert_allclose(result.values['calibrated']['ie_deg'], expected.values['calibrated']['ie_deg'], atol=1e-6)  # fmt: skip
    with pytest.raises(ProcedureError, match="there is no scan of this bone.*'landmarks'"):
        calibrate(standin(), replace(recording, scans={}))


def as_source(recording: Recording, **more) -> dict:
    tables = files.tables_of(recording)
    return {'kind': 'files', 'side': recording.side, **{k: {'rows': v} for k, v in tables.items()}, **more}


def test_a_real_leg_has_no_truth(standin):
    recording = record(standin())
    source = as_source(recording)
    del source['truth']
    result = run(procedure_from_dict({'source': source}))
    assert result.errors == {} and result.rmse() == {}
    np.testing.assert_allclose(
        result.values['calibrated']['flexion_deg'],
        calibrate(standin(), recording).values['calibrated']['flexion_deg'],
        atol=ROUNDED,
    )


def test_two_coordinate_systems_other_units_and_column_names(standin):
    """The tattoos from another system, in mm and under other names, with the transform between the two."""
    recording = record(standin())
    source = as_source(recording)
    away = inv_T(ELSEWHERE)
    rows = []
    for r in source['tattoos']['rows']:
        x, y, z = 1000 * apply_T(away, np.array([r['x'], r['y'], r['z']]))
        rows.append(
            {'hold': r['hold'], 'frame': r['frame'], 'marker': r['id'], 'bone': r['bone'], 'X': x, 'Y': y, 'Z': z}
        )
    source['tattoos'] = {
        'rows': rows,
        'units': 'mm',
        'columns': {'id': 'marker', 'x': 'X', 'y': 'Y', 'z': 'Z'},
        'transform': ELSEWHERE.tolist(),
    }
    result, expected = run(procedure_from_dict({'source': source})), calibrate(standin(), recording)
    for d in DOF:
        np.testing.assert_allclose(result.values['calibrated'][d], expected.values['calibrated'][d], atol=ROUNDED)


def test_points_from_several_sources_keep_their_labels(standin):
    recording = record(standin())
    source = as_source(recording)
    rows = [{k: v for k, v in r.items() if k != 'source'} for r in source['touches']['rows']]
    front = [r for r in rows if r['point'] == 'tibial tubercle']
    source['touches'] = [
        {'rows': [r for r in rows if r not in front], 'source': 'OptiTrack wand'},
        {'rows': front, 'source': 'camera marker'},
    ]
    mixed = record(procedure_from_dict({'source': source}))
    assert {t.source for t in mixed.holds[0].touches} == {'OptiTrack wand', 'camera marker'}
    run(procedure_from_dict({'source': source}))


def test_time_can_stand_for_the_hold(standin):
    recording = record(standin())
    source = as_source(recording)
    names = list(dict.fromkeys(r['hold'] for r in source['touches']['rows']))
    for name in ('touches', 'tattoos'):
        for r in source[name]['rows']:
            hold = r.pop('hold')
            r['time'] = 10.0 * names.index(hold) + 1 if hold else 1000.0 + r['frame'] / 10
    seen = {}
    for r in source['tattoos']['rows']:  # the frames within a hold at times of their own
        if r['time'] < 1000:
            r['time'] += 0.1 * len(seen.setdefault(r['time'], {}).setdefault(r['frame'], [])) + 0.001 * r['frame']
    del source['truth']
    source['hold_times'] = {'rows': [{'hold': n, 'from': 10.0 * i, 'to': 10.0 * i + 5} for i, n in enumerate(names)]}
    result, expected = run(procedure_from_dict({'source': source})), calibrate(standin(), recording)
    assert [h.name for h in result.holds] == names
    np.testing.assert_allclose(
        result.values['calibrated']['varus_deg'], expected.values['calibrated']['varus_deg'], atol=ROUNDED
    )


def test_measured_bone_poses_instead_of_points(standin):
    recording = record(standin())
    holds = [
        replace(h, touches=[], bones={s: B[k] for s, B in recording.truth.holds.items()})
        for k, h in enumerate(recording.holds)
    ]
    source = as_source(replace(recording, holds=holds, scans={}))
    assert not {'touches', 'scan'} & set(source)
    result = run(procedure_from_dict({'source': source}))
    np.testing.assert_allclose(
        result.values['calibrated']['ie_deg'],
        calibrate(standin(), recording).values['calibrated']['ie_deg'],
        atol=ROUNDED,
    )


def test_mistakes_in_files(tmp_path):
    good = {'rows': [{'hold': 'a', 'bone': 'femur', 'point': 'p', 'x': 0, 'y': 0, 'z': 0}]}
    for source, message in (
        ({'side': 'right'}, 'needs the table tattoos'),
        ({'side': 'up'}, "'right' or 'left'"),
        ({'side': 'right', 'touches': {'file': 'nowhere.csv'}, 'tattoos': good}, 'no file'),
        ({'side': 'right', 'touches': good, 'tattoos': good}, 'tattoos: no column id'),
        ({'side': 'right', 'touches': {**good, 'units': 'inch'}, 'tattoos': good}, 'expected one of m, cm, mm'),
        (
            {'side': 'right', 'touches': {'rows': [{**good['rows'][0], 'bone': 'elbow'}]}, 'tattoos': good},
            'unknown bone',
        ),
    ):
        with pytest.raises(ProcedureError, match=message):
            record(procedure_from_dict({'source': {'kind': 'files', 'folder': str(tmp_path), **source}}))
    with pytest.raises(ProcedureError, match='expected one of simulator, files'):
        record(procedure_from_dict({'source': {'kind': 'telepathy'}}))


def swap(recording: Recording, hold: int, a: str, b: str) -> Recording:
    names = {a: b, b: a}
    holds = list(recording.holds)
    touches = [Touch(t.bone, names.get(t.point, t.point), t.xyz, t.source) for t in holds[hold].touches]
    holds[hold] = replace(holds[hold], touches=touches)
    return replace(recording, holds=holds)


def test_swapped_and_missing_points_are_refused(standin):
    recording = record(standin())
    with pytest.raises(ProcedureError, match='swapped'):
        calibrate(standin(), swap(recording, 1, 'medial epicondyle', 'anterior cortex'))
    with pytest.raises(ProcedureError, match='swapped'):
        calibrate(standin(), swap(recording, 0, 'medial epicondyle', 'lateral epicondyle'))
    holds = list(recording.holds)
    holds[2] = replace(holds[2], touches=holds[2].touches[:2])
    with pytest.raises(ProcedureError, match='knee 90°, femur: 2 points'):
        calibrate(standin(), replace(recording, holds=holds))


def test_a_swap_that_fits_is_seen_against_the_tattoos(standin):
    """Three corners of an even triangle fit after a swap, with the bone turned over."""
    recording = record(standin())
    corners = {
        'medial epicondyle': (-0.04, 0, 0),
        'lateral epicondyle': (0.04, 0, 0),
        'anterior cortex': (0, 0.0, 0.07),
    }
    scans = {**recording.scans, 'FEMUR': Scan({n: np.array(p) for n, p in corners.items()})}
    holds = []
    for k, hold in enumerate(recording.holds):
        B = recording.truth.holds['FEMUR'][k]
        names = {'medial epicondyle': 'lateral epicondyle', 'lateral epicondyle': 'medial epicondyle'} if k == 1 else {}
        femur = [Touch('FEMUR', names.get(n, n), apply_T(B, np.array(p))) for n, p in corners.items()]
        holds.append(replace(hold, touches=femur + [t for t in hold.touches if t.bone == 'TIBIA']))
    with pytest.raises(ProcedureError, match='turned 180° against its tattoos'):
        calibrate(standin(), replace(recording, holds=holds, scans=scans, truth=None))


def test_a_leg_that_moves_during_a_hold_gives_a_warning(standin):
    recording = record(standin())
    holds = list(recording.holds)
    moved = [{i: p + [0.001 * f, 0, 0] for i, p in seen.items()} for f, seen in enumerate(holds[1].tattoos)]
    holds[1] = replace(holds[1], tattoos=moved)
    assert not any('moved' in w for w in calibrate(standin(), recording).warnings)
    assert any('knee 30°: the leg moved' in w for w in calibrate(standin(), replace(recording, holds=holds)).warnings)


def test_hip_angles_of_the_thigh():
    first = make_T(Rotation.from_rotvec([0.2, 0.5, -0.1]).as_matrix())
    for side, sign in (('right', 1), ('left', -1)):
        # flexion swings the thigh forward, side takes it to the midline, rotation turns it inward about its own axis
        turn = Rotation.from_euler('YXZ', [sign * 7, 35, 0], degrees=True) * Rotation.from_euler(
            'Z', sign * 9, degrees=True
        )
        now = first @ make_T(turn.as_matrix())
        out = pose_angles({'FEMUR': now[None], 'TIBIA': now[None]}, first, side)
        assert out['hip'][0] == pytest.approx(
            np.degrees(np.arctan2(np.tan(np.radians(35)), np.cos(np.radians(7)))), abs=1
        )
        assert out['hip_side'][0] == pytest.approx(7 * np.cos(np.radians(35)), abs=0.1)
        assert out['hip_rotation'][0] == pytest.approx(9, abs=3)


def test_sweep(standin):
    rows = sweep(standin(), 'wand.miss_mm', [0, 3], ['standin_000', 'standin_001'])
    assert [(r['body'], r['wand.miss_mm']) for r in rows] == [
        ('standin_000', 0),
        ('standin_000', 3),
        ('standin_001', 0),
        ('standin_001', 3),
    ]
    assert rows[0]['calibrated_varus_deg'] < rows[1]['calibrated_varus_deg']
    again = sweep(standin(), 'wand.miss_mm', [0, 3], repeats=2)
    assert [(r['wand.miss_mm'], r['repeat']) for r in again] == [(0, 0), (0, 1), (3, 0), (3, 1)]
    varus = [r['calibrated_varus_deg'] for r in again]
    assert varus[0] == varus[1] and varus[2] != varus[3]
    assert 'problem' in sweep(standin(), 'points.femur', [99])[0]
    json.dumps(rows)
