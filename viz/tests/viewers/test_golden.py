"""The four viewer payloads equal the goldens in golden/, recorded from the same inputs (golden_inputs.py) with
the viewers of calibrated_kabsch/report at b8784c0, before M3 moved them to knee_viz and their math to
evaluation/diagnostics.py.

Locally the comparison is exact: the sha256 of the payload text, and every leaf of the digest tree. With
CI=true (GitHub Actions sets it) numbers may differ by rtol 1e-9 / atol 1e-12 and hashed leaves are compared
by size only, as in the regression test: Linux and macOS math libraries can differ in the last bits. The local
run is the real guard. Re-record only for a deliberate change: viz/tests/viewers/record_golden.py.
"""

import json
import math
import os

import golden_inputs as gi
import golden_payloads as gp
import pytest

CI = os.environ.get('CI') == 'true'
RTOL, ATOL = 1e-9, 1e-12


def assert_matches(actual, golden, path: str = 'payload') -> None:
    """Walk the golden digest tree and the actual one together; the message names the first differing key."""
    if isinstance(golden, dict) and set(golden) == {'sha256', 'size'}:
        assert isinstance(actual, dict) and actual.get('size') == golden['size'], f'{path}: size differs'
        assert CI or actual['sha256'] == golden['sha256'], f'{path}: content differs'
    elif isinstance(golden, dict):
        assert isinstance(actual, dict) and list(actual) == list(golden), f'{path}: keys differ'
        for name in golden:
            assert_matches(actual[name], golden[name], f'{path}.{name}')
    elif isinstance(golden, list):
        assert isinstance(actual, list) and len(actual) == len(golden), f'{path}: length differs'
        for i, (a, g) in enumerate(zip(actual, golden, strict=True)):
            assert_matches(a, g, f'{path}[{i}]')
    elif CI and isinstance(golden, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        assert math.isclose(actual, golden, rel_tol=RTOL, abs_tol=ATOL), f'{path}: {actual} != {golden}'
    else:
        assert actual == golden and type(actual) is type(golden), f'{path}: {actual!r} != {golden!r}'


@pytest.mark.parametrize('name', list(gp.BUILDERS))
def test_payload_equals_the_golden(name, request):
    inputs = request.getfixturevalue(f'{name}_inputs')
    payload = gp.BUILDERS[name][1](inputs)
    golden = json.loads((gi.GOLDEN / f'{name}.json').read_text())
    actual = gi.record(payload)
    assert_matches(actual['tree'], golden['tree'])
    assert CI or actual['payload_sha256'] == golden['payload_sha256']


def test_the_comparison_names_the_key():
    golden = gi.record({'a': {'b': [1.0, 2.0]}, 'blob': 'x' * 300})['tree']
    with pytest.raises(AssertionError, match=r'payload\.a\.b\[1\]'):
        assert_matches(gi.record({'a': {'b': [1.0, 2.5]}, 'blob': 'x' * 300})['tree'], golden)
    other_blob = 'y' * (300 if not CI else 301)  # CI compares hashed leaves by size only
    with pytest.raises(AssertionError, match='payload.blob: (content|size) differs'):
        assert_matches(gi.record({'a': {'b': [1.0, 2.0]}, 'blob': other_blob})['tree'], golden)
