"""The result tables of the explorer page (knee_viz/results.py), from hand-made runner folders."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent / 'viewers'))
import explorer_files as ef

from calibrated_kabsch import paths
from knee_viz import results


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    return ef.write_inputs(tmp_path_factory.mktemp('results'))


def test_pooled_rmse_and_coverage_are_exact():
    rows = pd.DataFrame(
        {'g': ['a', 'a'], 'n': [1, 3], 'rmse_abs': [1.0, 3.0], 'coverage_68': [1.0, 0.0], 'coverage_95': [1.0, 1.0]}
    )
    p = results.pooled(rows, ['g']).iloc[0]
    assert p['rmse'] == pytest.approx(np.sqrt((1 * 1 + 3 * 9) / 4))
    assert p['coverage_68'] == pytest.approx(0.25) and p['coverage_95'] == pytest.approx(1.0)


def test_errors_rmse_leaves_out_frames_without_an_estimate():
    errors = pd.DataFrame({'m': ['a', 'a', 'a'], 'flexion_deg': [3.0, np.nan, 4.0], 'varus_deg': [1.0, 1.0, 1.0]})
    table = results.errors_rmse(errors, ['m'], ('flexion_deg', 'varus_deg')).set_index('dof')
    assert table.loc['flexion_deg', 'rmse'] == pytest.approx(np.sqrt(12.5)) and table.loc['flexion_deg', 'n'] == 2
    assert table.loc['varus_deg', 'n'] == 3


def test_bands_are_pooled_over_families_in_order_of_knee_angle(inputs):
    table = results.band_table(inputs.e0, ef.DATASET)
    one = table[(table['method'] == 'row_A') & (table['holds'] == 1) & (table['dof'] == 'varus_deg')]
    assert list(one['band']) == list(results.BANDS)  # saved in reverse
    assert one['rmse'].to_numpy() == pytest.approx(np.sqrt((10 * 1 + 30 * 9) / 40)) and (one['n'] == 40).all()


def test_floor_is_the_oracle_of_the_dataset_shown(inputs):
    floor = results.floor_table(inputs.e0, ef.DATASET)
    assert list(floor['dof']) == ['flexion_deg', 'varus_deg', 'ie_deg'] and list(floor.columns) == ['dof', 'rmse', 'n']
    assert floor['rmse'].to_numpy() == pytest.approx(np.sqrt((25 + 25 + 2500) / 3))


def test_placement_compares_both_layouts_on_the_motions_they_share(inputs):
    table = results.twins_table(inputs.e0, 'layout')
    by_set = table.groupby('dataset')['rmse'].unique()
    assert {d: list(v) for d, v in by_set.items()} == {'toy_c00': [4.0], ef.DATASET: [5.0]}  # not the third motion
    assert (table['n'] == 2).all()


def test_skin_repair_is_compared_on_every_motion(inputs):
    table = results.twins_table(inputs.e0, 'cover')
    rmse = {d: v.iloc[0] for d, v in table.groupby('dataset')['rmse']}
    pooled = np.sqrt((1 + 1 + 100) / 3)  # exam, random and ten times the error on the third motion
    assert rmse == {ef.DATASET: pytest.approx(5 * pooled), 'toy_covered_c00': pytest.approx(6 * pooled)}
    assert (table['n'] == 3).all()


def test_a_dataset_without_its_twin_is_not_compared(tmp_path):
    folder = ef.runner_folder(tmp_path, 'alone')
    ef.write_errors(
        folder, {'toy_covered_c00': 1.0, 'toy_covered_c05': 1.0, 'toy_strict_c05': 2.0, 'toy_strict_c09': 3.0}
    )
    assert set(results.twins_table(folder, 'cover')['dataset']) == {'toy_covered_c05', 'toy_strict_c05'}
    assert results.twins_table(folder, 'layout').empty


def test_coverage_stress_and_control_tables(inputs):
    coverage = results.coverage_table(inputs.coverage)
    assert coverage['coverage_95'].to_numpy() == pytest.approx((10 * 0.9 + 30 * 0.98) / 40)
    stress = results.stress_table(inputs.stress)
    assert {'median', 'p95', 'rmse', 'no_estimate_share', 'coverage_95'} <= set(stress.columns)
    assert set(results.sta_off_table(inputs.sta_off)['dataset']) == {ef.DATASET, 'toy_strict_sta_off'}


def test_only_splits_by_body_are_shown(tmp_path):
    folder = ef.runner_folder(tmp_path, 'by_frame', split='random_frames')
    with pytest.raises(ValueError, match='body_kfold'):
        results.source_line(folder)


def test_a_run_on_other_bodies_is_refused(tmp_path):
    folder = ef.runner_folder(tmp_path, 'other', datasets=('toy_strict_c05', '/data/toy_strict_c09'))
    results.check_dataset(folder, 'toy_strict_c09')
    with pytest.raises(ValueError, match='a run on toy_strict_c05, toy_strict_c09, the page shows toy_strict_c00'):
        results.check_dataset(folder, ef.DATASET)


def test_the_prior_of_the_page_on_other_placements(tmp_path):
    folder = ef.runner_folder(tmp_path, 'shift', 'placement_shift', (ef.DATASET, ef.ELSEWHERE, 'toy_not_on_the_page'))
    ef.write_errors(folder, {ef.ELSEWHERE: 7.0, 'toy_not_on_the_page': 9.0})
    table = results.shift_table(folder, ef.DATASET, {ef.DATASET: 'medium', ef.ELSEWHERE: 'elsewhere'})
    assert set(table['placement']) == {'elsewhere'} and set(table['method']) == {'row_A'}
    assert sorted(set(table['holds'])) == [0, 1, 2]
    with pytest.raises(ValueError, match='priors trained on'):
        results.shift_table(folder, ef.ELSEWHERE, {})


def test_latest_is_the_newest_run(tmp_path):
    for i, name in enumerate(('new', 'old')):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'run.json').write_text('{}')
        os.utime(tmp_path / name / 'run.json', (1000 - i, 1000 - i))
    assert results.latest(tmp_path).name == 'new'
    with pytest.raises(ValueError, match='no runner output'):
        results.latest(tmp_path / 'new')


def test_story_keeps_only_bold(inputs, tmp_path):
    story = results.story_points(inputs.story)
    assert story == {
        'limit': 'The <strong>shared</strong> slide.',
        'findings': ['<strong>One hold</strong> helps.', 'Two.'],
        'note': '',
        'source': 'STORY.md',
    }
    named = results.story_points(paths.REPO / 'docs' / 'plan' / 'STORY.md')
    assert named['source'] == 'docs/plan/STORY.md' and named['note']
    bad = tmp_path / 'STORY.md'
    bad.write_text('## The limit\n\na < b\n')
    with pytest.raises(ValueError, match='Findings so far'):
        results.story_points(bad)
