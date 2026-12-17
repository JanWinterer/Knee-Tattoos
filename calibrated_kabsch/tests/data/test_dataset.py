"""Dataset shards and the manifest (data/dataset.py): Trial -> shard file -> Trial gives the same trial.

Stand-in: the exam_fixed_hip motion (hip still) on the stand-in body, made 6-DOF with the default STA field
(seed 0), dense skin-vertex trial with 12 tattoos per segment, as in tests/regression/regression_cases.py.
SKEL: the local exam_fixed_hip trials of make_skel6dof_trials.py; those tests skip without SKEL exports.
Labels: synthetic, ASSUMED STA amplitudes.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.data import dataset, io
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.data.trial import Trial, Truth
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import motion_presets, sta_field
from calibrated_kabsch.sim.anthropometrics import measure_export
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz

SIDE = 'right'
STA_CONFIG = REPO / 'configs' / 'sta_default.json'
SKEL_TRIALS = REPO / 'output' / 'skel6dof' / 'trials'


@pytest.fixture(scope='module')
def standin(tmp_path_factory):
    """(trial, npz dict, motion table) of the stand-in exam_fixed_hip trial."""
    folder = tmp_path_factory.mktemp('standin')
    table = motion_presets.exam(hip_per_knee=0.0)
    export = make_standin_npz(SIDE, folder / 'skel_export_exam_fixed_hip_standin_right.npz', motion=table)
    data = augment_to_6dof(io.load_npz(export), table, SIDE)
    data = sta_field.apply_sta(data, table, sta_field.load_config(STA_CONFIG), SIDE)
    npz_path = save_npz(data, folder / 'skel6dof_exam_fixed_hip_standin_right_seed0.npz')
    return dense_trial(npz_path, n_per_segment=12), io.load_npz(npz_path), table


def info_of_export(npz: dict, body_id: str, anthropometrics: dict | None = None) -> dataset.ShardInfo:
    """The record of an exam_fixed_hip 6-DOF file: its body, its STA field as one artefact (labelled with the
    config's own ASSUMED note), motion and seed."""
    config = json.loads(npz['sta_config'])
    sta = dataset.Artefact('sta_default', config, int(npz['sta_seed']), config['note'])
    return dataset.ShardInfo(
        body=dataset.body_from_export(npz, body_id, anthropometrics),
        motion='exam_fixed_hip',
        artefacts=[sta],
        seed=0,
        label='synthetic; ASSUMED STA amplitudes',
        generator_version=str(npz['generator_version']),
    )


def through_file(trial, info, tmp_path, motion_table=None) -> dataset.Shard:
    """shard_from_trial, write_shard, read_shard."""
    path = dataset.write_shard(dataset.shard_from_trial(trial, info, motion_table), tmp_path / 'shard.npz')
    return dataset.read_shard(path)


def assert_points_equal(a: dict | None, b: dict | None) -> None:
    """{frame: {id: xyz}}: same frames, same ids per frame, the same float64 numbers bit for bit."""
    assert (a is None) == (b is None)
    if a is None:
        return
    assert list(a) == list(b)
    for frame in a:
        assert list(a[frame]) == list(b[frame]), frame
        for marker_id, xyz in a[frame].items():
            assert b[frame][marker_id].dtype == np.float64
            assert np.array_equal(b[frame][marker_id], xyz), (frame, marker_id)


def assert_trials_equal(a: Trial, b: Trial) -> None:
    """Every field of the two trials is equal; arrays exactly, NaN where NaN."""
    for name in ('name', 'side', 'fps', 'source', 'notes', 'calib_frames', 'calib_poses', 'landmarks', 'extras'):
        assert getattr(a, name) == getattr(b, name), name
    assert a.segment_map == b.segment_map and a.times == b.times and a.frames == b.frames
    assert_points_equal(a.markers, b.markers)
    if a.calib_snapshot is None:
        assert b.calib_snapshot is None
    else:
        assert_points_equal({0: a.calib_snapshot}, {0: b.calib_snapshot})
    assert (a.truth is None) == (b.truth is None)
    if a.truth is not None:
        for name in ('T_FT', 'B_F', 'B_T', 'knee_deg'):
            x, y = getattr(a.truth, name), getattr(b.truth, name)
            assert (x is None) == (y is None), name
            if x is not None:
                assert np.array_equal(x, y, equal_nan=True) and y.dtype == np.float64, name
        assert_points_equal(a.truth.points, b.truth.points)


def estimates_text(trial: Trial) -> str:
    return pipeline.run(trial).estimates.to_csv(index=False)


# --- round trip -----------------------------------------------------------------------------------------------


def test_standin_trial_round_trip_is_exact(standin, tmp_path):
    trial, npz, table = standin
    info = info_of_export(npz, 'standin_000')
    shard = through_file(trial, info, tmp_path, table)
    back = dataset.trial_from_shard(shard)
    assert_trials_equal(trial, back)
    assert dataset.shard_info(shard) == info
    pd.testing.assert_frame_equal(dataset.motion_table_of(shard), table.astype(float))
    assert shard['markers'].shape == (160, 24, 3) and shard['markers'].dtype == np.float64
    assert estimates_text(back) == estimates_text(trial)  # the run cannot tell the two apart


def test_round_trip_keeps_gaps_nan_holds_and_every_optional_part(standin, tmp_path):
    """Gaps in the frame numbers, unseen tattoos, an empty frame, unknown truth frames, ids only tracked or
    only mapped, truth points of other frames and ids, holds, snapshot, times, landmarks and extras."""
    base, npz, _ = standin
    markers = {f: dict(points) for f, points in base.markers.items() if f != 3}  # frame 3 missing: a gap
    markers[5] = {}  # nothing seen
    del markers[7][100], markers[7][205]
    markers[10][999] = np.array([0.1, -0.2, 0.7])  # tracked, but not in the segment map
    segment_map = dict(base.segment_map) | {998: ('IGNORE', False), 101: ('FEMUR', False)}  # 998 never seen
    B_F = base.truth.B_F.copy()
    B_F[20:23] = np.nan  # bone frame unknown there
    points = {f: dict(base.markers[f]) for f in range(10)}
    del points[2][200]
    trial = dataclasses.replace(
        base,
        markers=markers,
        segment_map=segment_map,
        calib_frames=[0, 1, 2],
        calib_poses=[[0, 1, 2], [50, 51]],
        calib_snapshot={m: p + 1e-4 for m, p in base.markers[0].items()},
        truth=Truth(T_FT=base.truth.T_FT, B_F=B_F, B_T=base.truth.B_T, points=points, knee_deg=None),
        landmarks={'femur': {'medial_epicondyle': [0.1, 0.2, 0.3]}},
        times={f: f / 10 + 1e-3 * f**2 for f in markers},
        extras=base.extras | {'note': 'test', 'n': 3},
    )
    shard = through_file(trial, info_of_export(npz, 'standin_000'), tmp_path)
    assert_trials_equal(trial, dataset.trial_from_shard(shard))
    column = {int(m): k for k, m in enumerate(shard['marker_ids'])}
    row = {int(f): i for i, f in enumerate(shard['frames'])}
    assert 3 not in row and np.isnan(shard['markers'][row[5]]).all()
    assert (
        np.isnan(shard['markers'][row[7], column[100]]).all() and np.isnan(shard['markers'][row[0], column[999]]).all()
    )
    assert shard['marker_segment'][column[999]] == '' and shard['marker_segment'][column[998]] == 'IGNORE'
    assert 'knee_deg' not in shard and 'motion_table' not in shard and dataset.motion_table_of(shard) is None


def test_a_marker_with_nan_coordinates_comes_back_absent(standin, tmp_path):
    """As from trial.save and trial.load: missing is absent, never a NaN entry."""
    base, npz, _ = standin
    markers = {f: dict(points) for f, points in base.markers.items()}
    markers[4][100] = np.array([np.nan, np.nan, np.nan])
    markers[4][101] = np.array([0.1, np.nan, 0.2])
    back = dataset.trial_from_shard(
        through_file(dataclasses.replace(base, markers=markers), info_of_export(npz, 'b'), tmp_path)
    )
    assert set(back.markers[4]) == set(base.markers[4]) - {100, 101}


def test_trial_without_truth_times_or_holds(standin, tmp_path):
    base, npz, _ = standin
    trial = dataclasses.replace(base, truth=None, times=None, calib_poses=None, calib_snapshot=None)
    shard = through_file(trial, info_of_export(npz, 'b'), tmp_path)
    assert not {'T_FT', 'B_F', 'B_T', 'true_points', 'times_s', 'calib_snapshot'} & set(shard)
    assert json.loads(shard['hold_frames']) is None
    assert_trials_equal(trial, dataset.trial_from_shard(shard))


def test_trials_from_one_shard_share_no_memory(standin, tmp_path):
    base, npz, _ = standin
    shard = through_file(base, info_of_export(npz, 'b'), tmp_path)
    first, second = dataset.trial_from_shard(shard), dataset.trial_from_shard(shard)
    first.markers[0][100] += 1.0
    assert np.array_equal(second.markers[0][100], base.markers[0][100])
    assert np.array_equal(shard['markers'][0, 0], base.markers[0][100])


def test_motion_table_must_have_one_row_per_frame(standin):
    trial, npz, table = standin
    with pytest.raises(ValueError, match='motion table has 159 rows, the trial 160 frames'):
        dataset.shard_from_trial(trial, info_of_export(npz, 'b'), table.iloc[1:])


def test_times_must_cover_every_frame(standin):
    trial, npz, _ = standin
    times = {f: f / 30 for f in trial.frames[:-1]}
    with pytest.raises(ValueError, match=r'no time for frames \[159\]'):
        dataset.shard_from_trial(dataclasses.replace(trial, times=times), info_of_export(npz, 'b'))


def test_write_shard_leaves_only_the_final_file(standin, tmp_path):
    trial, npz, _ = standin
    dataset.write_shard(dataset.shard_from_trial(trial, info_of_export(npz, 'b')), tmp_path / 'a.npz')
    assert [path.name for path in tmp_path.iterdir()] == ['a.npz']


def test_read_shard_refuses_another_format(standin, tmp_path):
    trial, npz, _ = standin
    shard = dataset.shard_from_trial(trial, info_of_export(npz, 'b'))
    shard['format_version'] = np.array(2)
    path = dataset.write_shard(shard, tmp_path / 'future.npz')
    with pytest.raises(ValueError, match='shard format 2, this code reads format 1'):
        dataset.read_shard(path)


# --- records --------------------------------------------------------------------------------------------------


def test_skel_body_record_round_trips_with_betas_shape_and_anthropometrics(standin, tmp_path):
    """The M5 bodies: SKEL gender and betas, stand-in shape parameters, anthropometrics and the body seed."""
    trial, npz, _ = standin
    for body in (
        dataset.Body(
            'skel_female_007',
            'skel',
            'female',
            betas=np.linspace(-1.0, 1.0, 10, dtype=np.float32),
            anthropometrics={'thigh_length_m': np.float32(0.41), 'calf_girth_m': 0.36},
            seed=np.int64(7),
        ),
        dataset.Body(
            'standin_003', 'standin', 'standin', shape={'femur_length_m': 0.44, 'calf_radius_m': 0.05}, seed=3
        ),
    ):
        info = dataclasses.replace(info_of_export(npz, 'x'), body=body)
        assert dataset.shard_info(through_file(trial, info, tmp_path)).body == body
    assert dataset.Body('a', 'skel', 'male', betas=np.float32([0.1])).betas == (float(np.float32(0.1)),)


def test_body_from_export(standin):
    _, npz, _ = standin
    body = dataset.body_from_export(npz, 'standin_000', {'thigh_length_m': 0.42})
    assert body == dataset.Body('standin_000', 'standin', 'standin', anthropometrics={'thigh_length_m': 0.42})
    skel = dataset.body_from_export(npz | {'gender': 'male', 'betas': np.ones(10, np.float32)}, 'skel_male_000')
    assert skel.generator == 'skel' and skel.betas == (1.0,) * 10


def test_body_refuses_unknown_anthropometrics():
    """The names are fixed (dataset.ANTHROPOMETRICS, MASTER_PLAN 5.5), so M9 features can rely on them."""
    every = dict.fromkeys(dataset.ANTHROPOMETRICS, 0.5)
    assert dataset.Body('a', 'skel', 'male', anthropometrics=every).anthropometrics == every
    with pytest.raises(ValueError, match=r"unknown anthropometrics \['thigh_circumference_m'\]"):
        dataset.Body('a', 'skel', 'male', anthropometrics={'thigh_circumference_m': 0.5})


def test_records_check_generator_gender_and_label():
    with pytest.raises(ValueError, match='generator'):
        dataset.Body('a', 'smpl', 'male')
    with pytest.raises(ValueError, match='SKEL gender'):
        dataset.Body('a', 'skel', 'standin')
    with pytest.raises(ValueError, match='stand-in gender'):
        dataset.Body('a', 'standin', 'male')
    with pytest.raises(ValueError, match='needs a label'):
        dataset.ShardInfo(dataset.Body('a', 'standin', 'standin'), 'exam', [], seed=0, label=' ')


def test_family_names_and_file_name():
    body = dataset.Body('standin_001', 'standin', 'standin')
    mix = [dataset.Artefact('linear_rigid', {}, 0), dataset.Artefact('press', {'depth_mm': 5.0}, 1)]
    info = dataset.ShardInfo(body, 'exam', mix, seed=np.int64(2), label='synthetic')
    assert info.family == 'linear_rigid+press' and mix[0].label == dataset.ARTEFACT_LABEL
    assert dataset.shard_file_name(info) == 'standin_001__exam__linear_rigid+press__seed2.npz'
    assert dataclasses.replace(info, artefacts=[]).family == dataset.NO_ARTEFACT


# --- SKEL (local exports only) --------------------------------------------------------------------------------


@pytest.mark.parametrize('kind', ['layout', 'dense'])
def test_skel_exam_fixed_hip_round_trip_is_exact(kind, tmp_path):
    folder = SKEL_TRIALS / f'{kind}_skel6dof_exam_fixed_hip_male_right_seed0'
    if not (folder / 'trial.json').exists():
        pytest.skip(f'no SKEL trial {folder.name} (needs the licensed SKEL models; see docs/SKEL_6DOF.md)')
    trial = trial_io.load(folder)
    if not Path(trial.extras['npz']).exists():
        pytest.skip(f'the 6-DOF file {trial.extras["npz"]} of {folder.name} is not on this machine')
    npz = io.load_npz(trial.extras['npz'])
    measures = measure_export(npz)  # no height_m: the M3b export predates it
    assert list(measures) == list(dataset.ANTHROPOMETRICS[1:])
    info = info_of_export(npz, 'skel_male_000', measures)
    table = pd.DataFrame(npz['motion_table'], columns=[str(c) for c in npz['motion_columns']])
    shard = through_file(trial, info, tmp_path, table)
    back = dataset.trial_from_shard(shard)
    assert_trials_equal(trial, back)
    assert dataset.shard_info(shard) == info and info.body.generator == 'skel' and len(info.body.betas) == 10
    assert len(back.frames) == 160 and (kind == 'dense') == (back.truth.points is None)
    pd.testing.assert_frame_equal(dataset.motion_table_of(shard), table)
    assert estimates_text(back) == estimates_text(trial)


# --- manifest -------------------------------------------------------------------------------------------------

CONFIG = {'name': 'test', 'bodies': 2, 'motions': ['exam_fixed_hip'], 'families': ['sta_default'], 'seed': 0}


def add_shards(folder: Path, manifest: dataset.Manifest, trial: Trial, infos) -> dataset.Manifest:
    """Write the shards of trial with these records into folder, add their rows and rewrite the manifest."""
    rows = []
    for info in infos:
        shard, name = dataset.shard_from_trial(trial, info), dataset.shard_file_name(info)
        dataset.write_shard(shard, folder / dataset.SHARDS_DIR / name)
        rows.append(dataset.manifest_row(shard, name))
    manifest = dataclasses.replace(manifest, shards=pd.concat([manifest.shards, pd.DataFrame(rows)], ignore_index=True))
    dataset.write_manifest(manifest, folder)
    return manifest


@pytest.fixture
def dataset_folder(standin, tmp_path):
    """Five shards of the stand-in trial with different records (two bodies, each with one holds shard,
    motion calibration_holds), their manifest, and the rows."""
    trial, npz, _ = standin
    base = info_of_export(npz, 'standin_000')
    other_body = dataclasses.replace(base, body=dataset.Body('standin_001', 'standin', 'standin', seed=1), seed=1)
    infos = [
        base,
        other_body,
        dataclasses.replace(base, artefacts=[], seed=2),
        dataclasses.replace(base, motion=dataset.HOLDS_MOTION, seed=10),
        dataclasses.replace(other_body, motion=dataset.HOLDS_MOTION, seed=11),
    ]
    folder = tmp_path / 'test'
    rows = []
    for info in infos:
        shard = dataset.shard_from_trial(trial, info)
        name = dataset.shard_file_name(info)
        dataset.write_shard(shard, folder / dataset.SHARDS_DIR / name)
        rows.append(dataset.manifest_row(shard, name, ('heldout_body',) if info.body.body_id == 'standin_001' else ()))
    manifest = dataset.Manifest('test', 'test 1.0', CONFIG, pd.DataFrame(rows))
    dataset.write_manifest(manifest, folder)
    return folder, manifest


def test_manifest_round_trip_and_consistency(dataset_folder):
    folder, manifest = dataset_folder
    back = dataset.read_manifest(folder)
    assert (back.name, back.generator_version, back.config) == ('test', 'test 1.0', CONFIG)
    assert back.config_hash == manifest.config_hash == dataset.json_hash(CONFIG)
    expected = manifest.shards.sort_values('file').reset_index(drop=True)
    pd.testing.assert_frame_equal(back.shards, expected)
    holds, exam = dataset.HOLDS_MOTION, 'exam_fixed_hip'
    assert back.shards['motion'].tolist() == [holds, exam, exam, holds, exam]
    assert back.shards['family'].tolist() == ['sta_default', 'none', 'sta_default', 'sta_default', 'sta_default']
    assert back.shards['split_tags'].tolist() == ['', '', '', 'heldout_body', 'heldout_body']
    assert (back.shards['n_frames'] == 160).all()
    assert dataset.check_manifest(folder) == []


def test_dataset_json_holds_no_time(dataset_folder):
    """Writing the same manifest twice gives the same bytes (generating a dataset twice must, too)."""
    folder, manifest = dataset_folder
    before = [(folder / name).read_bytes() for name in (dataset.DATASET_JSON, dataset.MANIFEST_CSV)]
    dataset.write_manifest(manifest, folder)
    assert [(folder / name).read_bytes() for name in (dataset.DATASET_JSON, dataset.MANIFEST_CSV)] == before
    assert set(json.loads(before[0])) == {'format_version', 'name', 'generator_version', 'config', 'config_hash'}


def test_check_manifest_needs_exactly_one_holds_shard_per_body(standin, dataset_folder):
    trial, npz, _ = standin
    folder, manifest = dataset_folder
    holds = manifest.shards[manifest.shards['motion'] == dataset.HOLDS_MOTION]
    second = holds[holds['body_id'] == 'standin_001']['file'].item()
    (folder / dataset.SHARDS_DIR / second).unlink()
    manifest = dataclasses.replace(manifest, shards=manifest.shards[manifest.shards['file'] != second])
    dataset.write_manifest(manifest, folder)
    assert dataset.check_manifest(folder) == [f'body standin_001: 0 holds shards ({dataset.HOLDS_MOTION}), expected 1']
    again = dataclasses.replace(info_of_export(npz, 'standin_000'), motion=dataset.HOLDS_MOTION, seed=12)
    add_shards(folder, manifest, trial, [again])
    assert dataset.check_manifest(folder) == [
        f'body standin_000: 2 holds shards ({dataset.HOLDS_MOTION}), expected 1',
        f'body standin_001: 0 holds shards ({dataset.HOLDS_MOTION}), expected 1',
    ]


def test_check_manifest_finds_each_problem(dataset_folder):
    folder, manifest = dataset_folder
    motion_shards = manifest.shards[manifest.shards['motion'] != dataset.HOLDS_MOTION]  # holds counts stay right
    first, second, third = sorted(motion_shards['file'])
    rows = pd.read_csv(folder / dataset.MANIFEST_CSV, keep_default_na=False)
    true_seed = int(rows.loc[rows['file'] == second, 'seed'].iloc[0])
    rows.loc[rows['file'] == second, 'seed'] = 9
    rows = pd.concat([rows, rows[rows['file'] == first]])  # listed twice
    rows.to_csv(folder / dataset.MANIFEST_CSV, index=False)
    (folder / dataset.SHARDS_DIR / third).unlink()
    shutil.copy(folder / dataset.SHARDS_DIR / first, folder / dataset.SHARDS_DIR / 'extra.npz')
    meta = json.loads((folder / dataset.DATASET_JSON).read_text())
    meta['config']['bodies'] = 3  # config changed, hash not
    (folder / dataset.DATASET_JSON).write_text(json.dumps(meta))
    problems = dataset.check_manifest(folder)
    assert len(problems) == 5, problems
    (folder / dataset.SHARDS_DIR / second).write_bytes(b'not an npz')  # reported, not raised
    assert any(problem.startswith(f'{second}: cannot read') for problem in dataset.check_manifest(folder))
    for expected in (
        'config_hash',
        f'{first}: listed 2 times',
        'extra.npz: in shards/ but not in manifest.csv',
        f'{third}: in manifest.csv but not in shards/',
        f'{second}: seed is 9 here, {true_seed} in the shard',
    ):
        assert any(expected in problem for problem in problems), expected


def test_check_manifest_needs_one_record_per_body(standin, dataset_folder):
    """The holds shard of a body (motion calibration_holds) carries the body's record; another record is reported."""
    trial, npz, _ = standin
    folder, manifest = dataset_folder
    base = info_of_export(npz, 'standin_000')
    other = dataclasses.replace(base, body=dataclasses.replace(base.body, seed=5), seed=4)
    add_shards(folder, manifest, trial, [other])
    first = dataset.shard_file_name(dataclasses.replace(base, motion=dataset.HOLDS_MOTION, seed=10))  # sorted first
    assert dataset.check_manifest(folder) == [
        f'{dataset.shard_file_name(other)}: body standin_000 has another record than in {first}'
    ]


def test_read_manifest_refuses_other_columns_or_format(dataset_folder):
    folder, _ = dataset_folder
    meta = json.loads((folder / dataset.DATASET_JSON).read_text())
    (folder / dataset.DATASET_JSON).write_text(json.dumps(meta | {'format_version': 2}))
    with pytest.raises(ValueError, match='dataset format 2'):
        dataset.read_manifest(folder)
    (folder / dataset.DATASET_JSON).write_text(json.dumps(meta))
    pd.read_csv(folder / dataset.MANIFEST_CSV).drop(columns='split_tags').to_csv(folder / dataset.MANIFEST_CSV)
    with pytest.raises(ValueError, match='columns'):
        dataset.read_manifest(folder)
