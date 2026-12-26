import numpy as np
import pytest

from wand_calibration.surface import hits, nearest, read_stl, unit_normals, write_stl

SQUARE = np.array(
    [[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], dtype=float
)  # in the plane z = 0


def test_hits():
    start, ways = np.array([0.3, 0.4, 0.5]), np.array([[0.0, 0, -1], [0, 0, 1], [1, 0, 0]])
    assert hits(start, ways, SQUARE, 1.0).tolist() == [True, False, False]
    assert not hits(start, ways[:1], SQUARE, 0.4)[0]  # too short to reach it
    starts = np.array([[0.3, 0.4, 0.5], [3, 0, 0.5]])  # one start per direction
    assert hits(starts, ways[[0, 0]], SQUARE, 1.0).tolist() == [True, False]


def test_nearest():
    place, face = nearest(np.array([[0.7, 0.2, 0.3], [0.2, 0.7, -0.1], [2, 0.5, 0]]), SQUARE)
    np.testing.assert_allclose(place, [[0.7, 0.2, 0], [0.2, 0.7, 0], [1, 0.5, 0]], atol=1e-12)
    assert face.tolist() == [0, 1, 0]
    np.testing.assert_allclose(unit_normals(SQUARE), [[0, 0, 1]] * 2)


def test_stl_keeps_the_surface(tmp_path):
    write_stl(tmp_path / 'a.stl', SQUARE / 10)
    np.testing.assert_allclose(read_stl(tmp_path / 'a.stl'), SQUARE / 10, atol=1e-8)
    np.testing.assert_allclose(read_stl(tmp_path / 'a.stl', 1.0), 100 * SQUARE, atol=1e-5)  # the file is in mm
    (tmp_path / 'b.stl').write_text('solid ascii')
    with pytest.raises(ValueError, match='not a binary STL'):
        read_stl(tmp_path / 'b.stl')
