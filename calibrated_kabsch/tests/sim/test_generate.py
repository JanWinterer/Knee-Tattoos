"""The generate command (sim/generate.py, cli generate): dataset folders, holds shards, split tags, determinism.

The fast tests use a tiny config (2 stand-in bodies, the 46-frame knee bend, 4 tattoos per segment). The slow
tests generate smoke twice, the first 4 bodies of standin_pop64, and two SKEL bodies (skipped without the licensed models).
Labels: synthetic, ASSUMED artefact amplitudes.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from calibrated_kabsch import cli, pipeline
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import DATASET_JSON, HOLDS_MOTION, SHARDS_DIR
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import Split, config_from_dict, load_dataset_config
from calibrated_kabsch.sim.population import sample_bodies

DATASETS = REPO / 'configs' / 'datasets'
TINY = {
    'name': 'tiny',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 2,
    'motions': ['knee_bend'],
    'mixes': [['nonuniform', 'depth_noise_d456', 'dropout'], ['nonuniform', 'dropout']],  # cheap families
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0.5, 'seed': 0},
}


def folder_bytes(folder: Path) -> dict[str, bytes]:
    """Every file of a dataset folder but the log, by relative path."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob('*'))
        if path.is_file() and path.name != gen.GENERATE_JSON
    }


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """The tiny dataset, generated with one worker."""
    out = tmp_path_factory.mktemp('tiny') / 'tiny'
    return gen.generate(config_from_dict(TINY), out, workers=1, git_commit='abc1234', git_dirty=False)


def test_tiny_dataset_is_consistent_with_one_holds_shard_per_body(tiny):
    assert dataset.check_manifest(tiny) == []
    rows = dataset.read_manifest(tiny).shards
    assert len(rows) == 4 and set(rows['body_id']) == {'standin_000', 'standin_001'}
    assert sorted(rows['motion']) == [HOLDS_MOTION, HOLDS_MOTION, 'knee_bend', 'knee_bend']
    assert dict(zip(rows['motion'], rows['n_frames'], strict=True)) == {HOLDS_MOTION: 85, 'knee_bend': 46}
    families = rows.groupby('body_id')['family'].unique().to_dict()
    assert {body: list(f) for body, f in families.items()} == {
        'standin_000': ['nonuniform+depth_noise_d456+dropout'],
        'standin_001': ['nonuniform+dropout'],
    }
    assert len(set(rows['seed'])) == 4  # every shard its own recording noise


def test_hold_flexions_change_only_the_holds_shards(tiny, tmp_path):
    """Six holds: the holds shard has six holds at the asked flexions; the motion shards' data stay the same
    (only the config hash in their meta changes)."""
    flexions = [0, 15, 30, 60, 90, 110]
    out = gen.generate(config_from_dict(TINY | {'hold_flexions_deg': flexions}), tmp_path / 'six', workers=1)
    assert dataset.check_manifest(out) == []
    rows = dataset.read_manifest(out).shards
    assert dict(zip(rows['motion'], rows['n_frames'], strict=True)) == {HOLDS_MOTION: 135, 'knee_bend': 46}
    for file in sorted((out / SHARDS_DIR).glob('*.npz')):
        ours, before = np.load(file), np.load(tiny / SHARDS_DIR / file.name)
        if HOLDS_MOTION in file.name:
            shard = dataset.read_shard(file)
            trial, table = dataset.trial_from_shard(shard), dataset.motion_table_of(shard)
            assert len(trial.calib_poses) == 6
            for hold, flexion in zip(trial.calib_poses, flexions, strict=True):
                np.testing.assert_allclose(table['flexion_deg'].to_numpy()[hold], flexion, atol=1e-9)
            continue
        assert ours.files == before.files
        for key in ours.files:
            if key == 'meta':  # another config hash, and tiny has a git commit
                blank = {'config_hash': '', 'git_commit': ''}
                assert json.loads(str(ours[key])) | blank == json.loads(str(before[key])) | blank
            else:
                np.testing.assert_array_equal(ours[key], before[key], err_msg=f'{file.name} {key}')


def test_split_and_family_tags(tiny):
    rows = dataset.read_manifest(tiny).shards
    splits = gen.body_split(2, Split(0.5, 0))
    for row in rows.itertuples():
        mix = row.family.split('+')
        index = int(row.body_id.removeprefix('standin_'))
        assert row.split_tags.split(';') == [f'body:{splits[index]}'] + [f'family:{name}' for name in mix]
    assert sorted(splits) == ['test', 'train']


def test_body_records_and_shard_records(tiny):
    """Every shard of a body carries its population record; skin families the body seed, recording ones the
    shard seed (tissue seed rule); the config hash, version and commit are in every shard."""
    config = config_from_dict(TINY)
    bodies = {body.body_id: body for body in sample_bodies(2, 'standin', 0)}
    for row in dataset.read_manifest(tiny).shards.itertuples():
        info = dataset.shard_info(dataset.read_shard(tiny / SHARDS_DIR / row.file))
        assert info.body == bodies[row.body_id]
        assert [a.seed for a in info.artefacts] == [info.body.seed] + [info.seed] * (len(info.artefacts) - 1)
        assert info.seed == gen.shard_seed(0, info.body.seed, info.motion)
        assert (info.config_hash, info.generator_version, info.git_commit) == (
            config.config_hash,
            gen.GENERATOR_VERSION,
            'abc1234',
        )
        assert info.label == TINY['label']


def test_dataset_json_and_log(tiny):
    meta = json.loads((tiny / DATASET_JSON).read_text())
    assert meta['config'] == config_from_dict(TINY).to_dict()
    log = json.loads((tiny / gen.GENERATE_JSON).read_text())
    assert (log['workers'], log['n_bodies'], log['n_shards'], log['git_commit'], log['git_dirty']) == (
        1,
        2,
        4,
        'abc1234',
        False,
    )
    assert log['shard_bytes'] == sum(p.stat().st_size for p in (tiny / SHARDS_DIR).iterdir())
    assert [path.name for path in tiny.parent.iterdir()] == ['tiny']  # no temporary folder left
    assert tiny.stat().st_mode & 0o777 == 0o755


def test_generating_again_gives_the_same_bytes_with_any_worker_count(tiny, tmp_path, monkeypatch, capsys):
    """Determinism, through the command line: 2 workers here, 1 in the fixture. Only generate.json differs."""
    config = tmp_path / 'tiny.json'
    config.write_text(json.dumps(TINY))
    neighbour = tmp_path / 'again.partial'  # another dataset whose name ends in .partial: left alone
    neighbour.mkdir()
    (neighbour / DATASET_JSON).write_text('{}')
    monkeypatch.setattr(pipeline, 'git_commit', lambda: 'abc1234')
    cli.main(['generate', '--config', str(config), '--out', str(tmp_path / 'again'), '--workers', '2'])
    assert 'Wrote' in capsys.readouterr().out
    again = folder_bytes(tmp_path / 'again')
    assert again == folder_bytes(tiny)
    assert len(again) == 6  # dataset.json, manifest.csv and 4 shards
    assert (neighbour / DATASET_JSON).read_text() == '{}'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['again', 'again.partial', 'tiny.json']


def test_a_failed_generation_leaves_nothing_behind(tmp_path):
    """A worker error (more tattoos than the patch region has) propagates; the temporary folder goes."""
    config = config_from_dict(TINY | {'n_bodies': 1, 'n_tattoos_per_segment': 10_000, 'split': {'test_fraction': 0}})
    with pytest.raises(ValueError, match='patch vertices'):
        gen.generate(config, tmp_path / 'failed', workers=1)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_folder_is_replaced_only_on_request(tiny, tmp_path):
    with pytest.raises(FileExistsError, match='overwrite'):
        gen.generate(config_from_dict(TINY), tiny)
    other = tmp_path / 'notes'
    other.mkdir()
    (other / 'mine.txt').write_text('keep me')
    with pytest.raises(FileExistsError, match='not a dataset folder'):
        gen.generate(config_from_dict(TINY), other, overwrite=True)
    assert (other / 'mine.txt').read_text() == 'keep me'
    with pytest.raises(SystemExit, match='generate: .*overwrite'):
        cli.main(['generate', '--config', str(DATASETS / 'smoke.json'), '--out', str(tiny)])


def test_shard_seeds_and_body_split():
    seeds = {gen.shard_seed(0, body, motion) for body in (1, 2) for motion in ('exam', HOLDS_MOTION)}
    assert len(seeds) == 4 and all(0 <= s < 2**32 for s in seeds)
    assert gen.shard_seed(1, 1, 'exam') != gen.shard_seed(0, 1, 'exam')
    split = gen.body_split(64, Split(0.25, 0))
    assert split.count('test') == 16 and split == gen.body_split(64, Split(0.25, 0)) != gen.body_split(
        64, Split(0.25, 1)
    )
    assert gen.body_split(3, Split(0.0, 0)) == ['train'] * 3


# --- slow: smoke twice, standin_pop64, SKEL -------------------------------------------------------------------


@pytest.mark.slow
def test_smoke_twice_gives_byte_identical_shards_and_manifest(tmp_path):
    config = load_dataset_config(DATASETS / 'smoke.json')
    first = gen.generate(config, tmp_path / 'first')
    second = gen.generate(config, tmp_path / 'second', workers=3)
    assert folder_bytes(first) == folder_bytes(second)
    assert dataset.check_manifest(first) == []
    rows = dataset.read_manifest(first).shards
    assert len(rows) == 24 and (rows['motion'] == HOLDS_MOTION).sum() == 8
    assert json.loads((first / gen.GENERATE_JSON).read_text())['wall_s'] < 60  # limit of make data-smoke


@pytest.mark.slow
def test_standin_pop64(tmp_path):
    """The config's counts follow from the split and mix rules; its first 4 bodies (one per mix, every motion
    and family) are generated. Bodies do not depend on the population size, so they are those of the full run."""
    config = load_dataset_config(DATASETS / 'standin_pop64.json')
    assert gen.body_split(config.n_bodies, config.split).count('test') == 16
    mixes = [config.mix_of(index) for index in range(config.n_bodies)]
    assert [mixes.count(mix) for mix in config.mixes] == [16] * len(config.mixes)
    prefix = dataclasses.replace(config, n_bodies=len(config.mixes))
    folder = gen.generate(prefix, tmp_path / config.name)
    assert dataset.check_manifest(folder) == []
    rows = dataset.read_manifest(folder).shards
    assert len(rows) == len(config.mixes) * (1 + len(config.motions))
    assert set(rows.drop_duplicates('body_id')['family']) == {'+'.join(mix) for mix in config.mixes}
    holds = rows[rows['motion'] == HOLDS_MOTION]['body_id']
    assert len(holds) == holds.nunique() == len(config.mixes)


@pytest.mark.slow
def test_skel_bodies(skel_models, tmp_path):
    """Two SKEL bodies of skel_pop32 (male and female) with one motion: exported, measured, consistent."""
    values = json.loads((DATASETS / 'skel_pop32.json').read_text())
    two = {'name': 'skel_two', 'n_bodies': 2, 'motions': ['screw_home'], 'split': {'test_fraction': 0.5}}
    config = config_from_dict(values | two)
    folder = gen.generate(config, tmp_path / config.name, workers=2)
    assert dataset.check_manifest(folder) == []
    rows = dataset.read_manifest(folder).shards
    assert sorted(rows['gender']) == ['female', 'female', 'male', 'male']
    population = {body.body_id: body for body in sample_bodies(2, 'skel', 0)}
    for row in rows.itertuples():
        shard = dataset.read_shard(folder / SHARDS_DIR / row.file)
        body = dataset.shard_info(shard).body
        assert body.betas == population[body.body_id].betas
        assert list(body.anthropometrics) == list(dataset.ANTHROPOMETRICS)
        trial = dataset.trial_from_shard(shard)
        assert np.allclose(trial.truth.T_FT[0], np.eye(4), atol=1e-6)  # rest pose at frame 0
        assert len(trial.markers[0]) == 2 * config.n_tattoos_per_segment


def test_layout_from_takes_the_tattoos_of_another_dataset(tiny, tmp_path):
    """The same bodies, tattoos and calibration holds, with other motions."""
    config = config_from_dict(TINY | {'name': 'hip', 'motions': ['hip_holds'], 'layout_from': str(tiny)})
    out = gen.generate(config, tmp_path / 'hip', workers=1)
    assert dataset.check_manifest(out) == []
    rows = {folder: dataset.read_manifest(folder).shards.set_index(['body_id', 'motion']) for folder in (tiny, out)}
    for body in ('standin_000', 'standin_001'):
        mine, theirs = (np.load(f / SHARDS_DIR / rows[f].loc[(body, HOLDS_MOTION), 'file']) for f in (out, tiny))
        for key in theirs.files:
            if key not in ('meta', 'trial'):
                np.testing.assert_array_equal(mine[key], theirs[key], err_msg=key)
        extras = [json.loads(str(shard['trial']))['extras']['tattoo_vertices'] for shard in (mine, theirs)]
        assert extras[0] == extras[1]
        assert rows[out].loc[(body, 'hip_holds'), 'n_frames'] == 85
    with pytest.raises(ValueError, match='layout_from'):
        gen.layout_elsewhere(config, 'standin_999')
