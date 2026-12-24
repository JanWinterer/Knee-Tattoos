"""Tests for data/io: marker tables, segment maps and configs that extend another one."""

import json

import numpy as np
import pytest

from calibrated_kabsch.data import io


def test_marker_io_roundtrip(tmp_path):
    pts = {0: {1: np.array([0.1, 0.2, 0.3]), 2: np.array([0.0, -0.1, 0.5])}, 1: {1: np.array([0.11, 0.2, 0.3])}}
    io.write_markers(tmp_path / 'm.csv', pts, fps=30)
    back = io.read_markers(tmp_path / 'm.csv')
    assert set(back[1]) == {1}  # the missing marker is absent, not zero
    assert np.allclose(back[0][2], pts[0][2])
    assert np.isclose(io.read_times(tmp_path / 'm.csv')[1], 1 / 30)


def test_reads_world_table_format(tmp_path):
    (tmp_path / 'w.csv').write_text(
        'frame,time_s,marker_id,x_m,y_m,z_m,occluded,valid\n0,0.0,5,0.1,0.2,0.3,0,1\n0,0.0,6,0,0,0,1,0\n'
    )
    back = io.read_markers(tmp_path / 'w.csv')
    assert set(back[0]) == {5}


def test_segment_map_roundtrip(tmp_path):
    m = {1: ('FEMUR', True), 2: ('TIBIA', False), 3: ('IGNORE', True)}
    io.write_segment_map(tmp_path / 's.csv', m)
    assert io.read_segment_map(tmp_path / 's.csv') == m


def test_write_markers_precision_and_times(tmp_path):
    pts = {0: {1: np.array([0.123456789, 0.0, 0.5])}, 1: {1: np.array([0.1, 0.2, 0.3])}}
    io.write_markers(tmp_path / 'm.csv', pts, fps=30, times={0: 0.0, 1: 0.07}, decimals=9)
    assert io.read_markers(tmp_path / 'm.csv')[0][1][0] == 0.123456789
    assert io.read_times(tmp_path / 'm.csv')[1] == 0.07


def write_config(folder, stem, **values):
    path = folder / f'{stem}.json'
    path.write_text(json.dumps(values))
    return path


def test_a_config_overrides_the_one_it_extends(tmp_path):
    write_config(tmp_path, 'base', name='base', label='a', bodies=4, seed=1, noise=2)
    write_config(tmp_path, 'middle', name='middle', label='b', extends='base', bodies=8)
    top = write_config(tmp_path, 'top', name='top', label='c', extends='middle', side='left', noise=None)
    assert io.read_config(top) == {'name': 'top', 'label': 'c', 'bodies': 8, 'seed': 1, 'side': 'left'}


def test_a_config_never_takes_over_a_label(tmp_path):
    write_config(tmp_path, 'base', name='base', label='a')
    with pytest.raises(ValueError, match='its own name and label'):
        io.read_config(write_config(tmp_path, 'top', name='top', extends='base'))


def test_configs_that_extend_each_other_are_refused(tmp_path):
    write_config(tmp_path, 'a', name='a', label='a', extends='b')
    with pytest.raises(ValueError, match='a -> b -> a'):
        io.read_config(write_config(tmp_path, 'b', name='b', label='b', extends='a').with_name('a.json'))
