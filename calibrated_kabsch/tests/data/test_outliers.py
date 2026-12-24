import numpy as np

from calibrated_kabsch.data.outliers import add_gross_outliers

SEGMENT_MAP = {0: ('FEMUR', True), 1: ('FEMUR', True), 5: ('TIBIA', True), 9: ('IGNORE', False)}


def test_segments_with_one_or_no_tattoo_are_handled():
    """Few tattoos in view: one is moved if there is one, an empty segment stays empty."""
    markers = {f: {0: np.zeros(3), 9: np.ones(3)} for f in range(20)}
    out, moved = add_gross_outliers(markers, SEGMENT_MAP, 1.0, 20.0, 0, [])
    assert moved == {(f, 0) for f in range(20)}
    assert all(set(points) == {0, 9} and np.array_equal(points[9], np.ones(3)) for points in out.values())
    np.testing.assert_allclose([np.linalg.norm(points[0]) for points in out.values()], 0.020)
    assert all(np.array_equal(points[0], np.zeros(3)) for points in markers.values())  # the input stays


def test_skipped_frames_stay_and_a_seed_repeats():
    rng = np.random.default_rng(1)
    markers = {f: {m: rng.normal(size=3) for m in SEGMENT_MAP} for f in range(40)}
    _, moved = add_gross_outliers(markers, SEGMENT_MAP, 0.5, 20.0, 3, [0, 1])
    assert len({f for f, _ in moved}) == 19 and not {f for f, _ in moved} & {0, 1}
    assert moved == add_gross_outliers(markers, SEGMENT_MAP, 0.5, 20.0, np.random.default_rng(3), [0, 1])[1]
