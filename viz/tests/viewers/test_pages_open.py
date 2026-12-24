"""Every viewer page starts in a real browser: no script error, the 3D view is there and the charts are drawn."""

import browser
import golden_payloads as gp
import pytest

from knee_viz.viewers import page

CHART = {'demo': 'id="cA"', 'skel': 'id="cA"', 'robust': 'id="errors"', 'multi_pose': 'id="errors"'}


@pytest.mark.slow
@pytest.mark.parametrize('name', list(gp.BUILDERS))
def test_the_page_starts_without_script_errors(name, request, tmp_path):
    payload = gp.BUILDERS[name][1](request.getfixturevalue(f'{name}_inputs'))
    out = page.write_page(tmp_path / f'{name}.html', f'{name}.html', payload)
    dom, errors = browser.open_page(out, '', tmp_path / 'profile', virtual_ms=1500)
    assert not errors
    body = dom[dom.rindex('<body') :]
    assert '<canvas' in body and 'unavailable' not in body.split('<script')[0]
    assert '<path' in body.split(CHART[name], 1)[1][:20000], 'the first chart has no line'


@pytest.mark.slow
def test_a_script_error_is_seen(tmp_path):
    broken = tmp_path / 'broken.html'
    broken.write_text('<!DOCTYPE html><body><script>notDefined();</script></body>')
    assert browser.open_page(broken, '', tmp_path / 'profile')[1]
