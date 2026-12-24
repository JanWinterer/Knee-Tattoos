"""Payload encoding (knee_viz/viewers/payload.py): rounding with NaN as null, transforms as 12 numbers, |error|
statistics, and the trial-level blocks the robust and multi-pose pages share."""

import base64
import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.core import knee_angles
from knee_viz.viewers import payload


def test_rounded_gives_python_floats_and_null_for_nan():
    values = np.array([[1.23456, np.nan], [-0.00004, np.inf]])
    out = payload.rounded(values, 3)
    assert out == [[1.235, None], [-0.0, None]] and type(out[0][0]) is float
    assert payload.rounded(np.float64(np.nan), 2) is None and payload.rounded(2.0049, 2) == 2.0
    assert json.dumps(payload.rounded(np.zeros((0, 3)), 2)) == '[]'


def test_rounded_equals_rounding_each_entry():
    values = np.random.default_rng(0).normal(size=(50, 4, 3)) * 100
    values[3, 1, 2] = np.nan
    expected = [[[None if np.isnan(v) else float(np.round(v, 4)) for v in row] for row in block] for block in values]
    assert payload.rounded(values, 4) == expected


def test_transforms_go_as_their_top_three_rows():
    T = np.stack([np.eye(4), np.full((4, 4), np.nan)])
    T[0, :3, 3] = [0.1234567, 2.0, -3.0]
    out = payload.mat12_list(T)
    assert out[0] == [1.0, 0.0, 0.0, 0.123457, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, -3.0] and out[1] == [None] * 12
    decoded = np.frombuffer(base64.b64decode(payload.flat12(T)), dtype=np.float32).reshape(2, 12)
    np.testing.assert_array_equal(decoded[0], T[0, :3, :].ravel().astype(np.float32))


def test_dof_summary_is_the_abs_error_statistics():
    rng = np.random.default_rng(2)
    errors = pd.DataFrame({dof: rng.normal(size=30) for dof in knee_angles.DOF})
    errors.loc[4, 'flexion_deg'] = np.nan
    out = payload.dof_summary(errors)
    absolute = errors['flexion_deg'].abs()
    assert out['flexion_deg'] == {
        'median': float(absolute.median()),
        'p95': float(absolute.quantile(0.95)),
        'max': float(absolute.max()),
    }
    assert set(payload.dof_summary(errors, ('median',))['varus_deg']) == {'median'}


def test_tattoo_heights_are_above_the_knee_in_mm():
    diag = {
        'ids': np.array([100, 200]),
        'segment': np.array(['FEMUR', 'TIBIA']),
        'P0': np.array([[0, 0.12, 0], [0, -0.08, 0]]),
    }
    out = payload.tattoos_payload(diag, knee0=np.array([0.0, 0.02, 0.0]))
    assert out == {'ids': [100, 200], 'seg': ['FEMUR', 'TIBIA'], 'height_mm': [100.0, -100.0]}


def test_pack_keeps_values_to_the_step_and_nan(rng):
    from test_explorer import unpack

    pack = payload.Pack()
    values = rng.normal(size=(3, 2, 50)) * 40
    values[1, 0, 4:7] = np.nan
    wide = np.array([[-1e6, 0.0, 1e6]])  # needs a coarser step than asked for
    whole = np.array([[0, 65535, 7], [3, 3, 3]])
    pack.add('values', values, 1e-2)
    pack.add('empty', np.full((2, 4), np.nan), 1e-2)
    pack.add('wide', wide, 1e-3)
    pack.add_ints('whole', whole)
    out = pack.encoded()
    np.testing.assert_allclose(unpack(out, 'values'), values, atol=0.5e-2 + 1e-9)
    assert np.isnan(unpack(out, 'empty')).all()
    np.testing.assert_allclose(unpack(out, 'wide'), wide, atol=2e6 / 65000)
    np.testing.assert_array_equal(unpack(out, 'whole'), whole)
    with pytest.raises(ValueError, match='0 to 65535'):
        pack.add_ints('negative', np.array([-1]))
