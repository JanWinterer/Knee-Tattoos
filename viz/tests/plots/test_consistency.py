"""python -m knee_viz consistency: error_vs_k_<family>.png from the saved M8c step 6 results (plots/consistency.py).

Hand-made table.csv and consistency.json in the format of calibrated_kabsch/learning/consistency.py.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.paths import CONSISTENCY_JSON
from knee_viz import cli
from knee_viz.plots import consistency
from knee_viz.plots.consistency import colour, draw, figure_name, read_consistency, write_consistency_figures

LABEL = 'synthetic: SKEL and stand-in bodies; ASSUMED artefact amplitudes; TRACKING-ONLY'
KS = (0, 1, 2, 3, 4, 5)
FAMILIES = ('linear_rigid', 'hip_driven')


def oracle_value(generator: str, c: float, dof: str) -> float:
    return 0.05 + 0.01 * c + (0.02 if generator == 'skel' else 0.0) + (0.03 if dof == 'varus_deg' else 0.0)


def fake_results(folder, with_oracle=True):
    """A results folder as python -m calibrated_kabsch consistency writes it (the files the figure reads)."""
    rows = []
    for generator, name in (('skel', 'skel_pop32'), ('standin', 'standin_pop64')):
        for c in (0.0, 0.5, 0.9):
            dataset = f'{name}_c{int(round(c * 10)):02d}'
            for family in FAMILIES:
                for dof in ('flexion_deg', 'varus_deg'):
                    key = dict(dataset=dataset, generator=generator, consistency=c, family=family, dof=dof)
                    rows.append({**key, 'method': 'kabsch', 'row': '', 'holds': 0, 'rmse_abs': 0.8})
                    if with_oracle:
                        value = oracle_value(generator, c, dof)
                        rows.append({**key, 'method': 'oracle_floor', 'row': '', 'holds': 0, 'rmse_abs': value})
                    for k in KS:
                        only = 0.4 / (1 + k)
                        rows.append({**key, 'method': 'holds_only', 'row': '', 'holds': k, 'rmse_abs': only})
                        for row in ('A', 'B', 'A-spline'):
                            rows.append(
                                {
                                    **key,
                                    'method': 'prior_holds',
                                    'row': row,
                                    'holds': k,
                                    'rmse_abs': only * (1 - c / 2),
                                }
                            )
    table = pd.DataFrame(rows).assign(p95_abs=1.0, n_frames=100)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / 'table.csv', index=False)
    record = {
        'label': LABEL,
        'family': FAMILIES[0],
        'families': list(FAMILIES),
        'extra_hold_order_deg': [90, 30, 60, 110, 15],
        'command': 'python -m calibrated_kabsch consistency',
        'git_commit': 'abcdef0123',
        'git_dirty': False,
    }
    (folder / CONSISTENCY_JSON).write_text(json.dumps(record))
    return folder


def texts(fig) -> str:
    return ' '.join(t.get_text() for t in fig.texts) + ' '.join(
        t.get_text() for leg in fig.legends for t in leg.get_texts()
    )


def test_one_figure_per_family_with_labels(tmp_path):
    folder = fake_results(tmp_path / 'consistency')
    written = write_consistency_figures(folder)
    assert [p.name for p in written] == [figure_name(f) for f in FAMILIES]  # main family first
    assert all(p.stat().st_size > 10_000 for p in written)
    record, table = read_consistency(folder)
    fig = draw(record, table, FAMILIES[0])
    words = texts(fig) + fig._suptitle.get_text()
    for word in (LABEL, 'CALIB_ORACLE', 'never a result', 'synthetic', 'TRACKING-ONLY', 'consistency 0.9', 'RMSE'):
        assert word in words, word
    assert [ax.get_title(loc='left').split('\n')[0] for ax in fig.axes[:2]] == [
        'SKEL bodies',
        'stand-in bodies (CI and no-licence fallback)',
    ]


def test_oracle_floor_is_one_dashed_line_across_all_k(tmp_path):
    record, table = read_consistency(fake_results(tmp_path / 'consistency'))
    fig = draw(record, table, FAMILIES[0])
    axes = np.array(fig.axes).reshape(2, 2)
    for r, dof in enumerate(('flexion_deg', 'varus_deg')):
        for col, generator in enumerate(('skel', 'standin')):
            ax = axes[r, col]
            dashed = [line for line in ax.get_lines() if line.get_linestyle() == '--']
            assert len(dashed) == 3  # one per consistency level
            for line, c in zip(dashed, (0.0, 0.5, 0.9), strict=True):
                assert list(line.get_xdata()) == [KS[0], KS[-1]]
                assert np.allclose(line.get_ydata(), oracle_value(generator, c, dof))
                assert line.get_color() == colour(c)
            assert len(ax.get_lines()) == 9  # row A, holds only and the oracle floor per level
            solid = [line for line in ax.get_lines() if line.get_linestyle() == '-']
            assert [list(line.get_xdata()) for line in solid] == [list(KS)] * 3
            assert np.allclose(solid[2].get_ydata(), 0.4 / (1 + np.array(KS)) * (1 - 0.9 / 2))  # row A only


def test_colour_follows_the_level_not_its_rank():
    assert colour(0.0) == consistency.RAMP[0] and colour(1.0) == consistency.RAMP[-1]
    assert colour(0.5) != colour(0.9) != colour(0.0)
    with pytest.raises(ValueError, match='outside'):
        colour(1.5)


def test_refused_without_results_or_oracle(tmp_path):
    with pytest.raises(ValueError, match='run python -m calibrated_kabsch consistency first'):
        read_consistency(tmp_path)
    with pytest.raises(ValueError, match='oracle_floor'):
        read_consistency(fake_results(tmp_path / 'old', with_oracle=False))
    record, table = read_consistency(fake_results(tmp_path / 'new'))
    with pytest.raises(ValueError, match='no rows of the family'):
        draw(record, table, 'nonlinear_flexion')
    old = fake_results(tmp_path / 'before_rmse')
    pd.read_csv(old / 'table.csv').rename(columns={'rmse_abs': 'median_abs'}).to_csv(old / 'table.csv', index=False)
    with pytest.raises(ValueError, match='rmse_abs'):
        read_consistency(old)


def test_refused_when_two_datasets_share_a_generator_and_level(tmp_path):
    record, table = read_consistency(fake_results(tmp_path / 'consistency'))
    twin = table[table['dataset'] == 'skel_pop32_c00'].assign(dataset='skel_pop32_sta_off')
    with pytest.raises(ValueError, match='skel at 0: skel_pop32_c00, skel_pop32_sta_off'):
        draw(record, pd.concat([table, twin]), FAMILIES[0])


def test_skel_only_results_draw_one_column(tmp_path):
    record, table = read_consistency(fake_results(tmp_path / 'consistency'))
    fig = draw(record, table[table['generator'] == 'skel'], FAMILIES[0])
    assert len(fig.axes) == 2 and fig.axes[0].get_title(loc='left').startswith('SKEL bodies')


def test_cli_draws_the_saved_results(tmp_path, capsys):
    folder = fake_results(tmp_path / 'consistency')
    cli.main(['consistency', str(folder)])
    out = capsys.readouterr().out
    assert all(f'Wrote {folder / figure_name(f)}' in out for f in FAMILIES)
    with pytest.raises(SystemExit, match='consistency first'):
        cli.main(['consistency', str(tmp_path / 'empty')])
