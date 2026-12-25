"""The fit of the explorer page (static/explorer/fit.js) against the Python code, frame by frame: a small dataset is
generated, fitted and tested in Python with every tattoo and with some of them left out; the page fits the same choices in
headless Chrome from its own packed data. Skips without Chrome."""

import json
from dataclasses import replace
from itertools import takewhile

import numpy as np
import pandas as pd
import pytest
from browser import element_json, open_page

from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.experiments.evaluate import evaluate, kfold
from calibrated_kabsch.experiments.methods.base import make_eval_body
from calibrated_kabsch.experiments.viewer_predictions import SAVED_AS, write_predictions
from calibrated_kabsch.learning.folds import body_targets, load_fold_data
from calibrated_kabsch.learning.holds import hold_observations
from calibrated_kabsch.sim.body_view import write_views
from calibrated_kabsch.sim.dataset_config import config_from_dict
from calibrated_kabsch.sim.generate import generate
from knee_viz.viewers import explorer
from knee_viz.viewers.estimates import dof_errors, joint_centre_error

pytestmark = pytest.mark.slow

SMALL = {
    'name': 'small',
    'label': 'synthetic test data, ASSUMED amplitudes',
    'generator': 'standin',
    'n_bodies': 8,
    'motions': ['random'],
    'mixes': [['nonlinear_flexion', 'nonuniform', 'depth_noise_d456', 'dropout']],
    'hold_flexions_deg': [0, 30, 60, 90],
}
KS, N_FOLDS = (0, 1, 2), 2
# tattoos left out, by position: the first 8 are on the femur, the others on the tibia
CHOICES = {
    'all': [],
    'two off': [0, 12],
    'three per bone': [3, 4, 5, 6, 7, 11, 12, 13, 14, 15],
    'femur lost': [0, 1, 2, 3, 4, 5],
}
STEPS = """<script>
(async () => {
  const out = {}, choices = %s, names = ['error', 'sd', 'flag', 'status', 'rms', 'R', 't'];
  await ready;
  for (const [id, body] of Object.entries(DATA.bodies)) {
    const get = await openBody(body.pack); out[id] = {statuses: body.statuses};
    for (const place of DATA.placements) for (const [name, off] of Object.entries(choices)) {
      const fit = new TattooFit(get, body, place, body.tattoos[place.id].segments.map((_, n) => !off.includes(n))), made = fit.motion('random');
      out[id][`${place.id} ${name}`] = {summary: fit.summary(), ...Object.fromEntries(names.map(n => [n, {shape: made[n].shape, data: [...made[n].data].map(v => Number.isFinite(v) ? v : null)}]))};
    }
  }
  const pre = document.createElement('pre'); pre.id = 'selftest'; pre.textContent = JSON.stringify({bodies: out, check: $('#fitCheck').textContent}); document.body.append(pre);
})();
</script>"""


def without(d, body: str, off: list[int]):
    """A test body as if these tattoos were not there, in the motions and in the holds."""
    trials = {
        motion: replace(
            t, markers={f: {m: x for m, x in seen.items() if m not in off} for f, seen in t.markers.items()}
        )
        for motion, t in d.trials[body].items()
    }
    targets = body_targets(trials)
    usable = {h.index: h for h in hold_observations(trials[HOLDS_MOTION], targets[HOLDS_MOTION])}
    order = [usable[h.index] for h in takewhile(lambda h: h.index in usable, d.orders[body])]
    return make_eval_body(body, d.family_of[body], targets, order, KS)


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    """(what the page fitted, what Python fitted: body and choice -> its BodyResult)."""
    root = tmp_path_factory.mktemp('fit_browser')
    config = config_from_dict(SMALL)
    data = generate(config, root / 'small', workers=1)
    d = load_fold_data(data, N_FOLDS)
    python = {}
    versions = list(CHOICES.values())
    for fold in evaluate(kfold(d, KS, N_FOLDS), SAVED_AS, lambda _, body: [without(d, body, off) for off in versions]):
        for i, result in enumerate(fold.bodies):
            python[result.body.body_id, list(CHOICES)[i % len(versions)]] = result
    write_predictions(data, root / 'files' / 'predictions', KS, N_FOLDS, rank_holds=1)
    write_views(config, data, d.bodies, root / 'files' / 'mesh', workers=1)
    html = explorer.write_explorer(explorer.ExplorerInputs(root / 'files'), root / 'page.html')
    html.write_text(html.read_text().replace('</body>', STEPS % json.dumps(CHOICES) + '</body>'))
    dom, errors = open_page(html, '', root / 'profile', virtual_ms=6000)
    assert not errors
    return element_json(dom, 'selftest'), python


def page_array(made: dict, name: str) -> np.ndarray:
    return np.array(made[name]['data'], dtype=float).reshape(made[name]['shape'])


@pytest.mark.parametrize('choice', CHOICES)
def test_the_page_fits_as_python_does(fitted, choice):
    page, python = fitted
    compared = 0
    for body, statuses in ((b, v['statuses']) for b, v in page['bodies'].items()):
        made, result = page['bodies'][body][f'as_recorded {choice}'], python[body, choice]
        t = result.body.targets['random']
        true = t.B_true
        assert [statuses[int(s)] for s in page_array(made, 'status')] == t.status
        rms = np.stack([t.rms_mm[seg] for seg in ('FEMUR', 'TIBIA')])
        np.testing.assert_allclose(page_array(made, 'rms'), rms, atol=0.01)
        error, sd, flag = (page_array(made, name) for name in ('error', 'sd', 'flag'))
        for r, (method, k) in enumerate([('kabsch', 0), *((m, k) for k in KS for m in ('holds_only', 'row_A'))]):
            if k not in result.body.ks:  # too few tattoos: no hold can be used
                assert np.isnan(error[r]).all()
                continue
            e = result.of(method, k)['random']
            six = dof_errors(true, e.bones, t.side)
            np.testing.assert_allclose(error[r, :6], six, atol=0.01, err_msg=f'{body} {method} {k}')
            np.testing.assert_allclose(error[r, 6:], joint_centre_error(true['FEMUR'], e.bones['FEMUR']), atol=0.01)
            for i, dof in enumerate(('flexion_deg', 'varus_deg')):
                if method != 'kabsch':
                    np.testing.assert_allclose(
                        sd[r, i][~np.isnan(six[0])], e.predictive_sd[dof][~np.isnan(six[0])], atol=0.01
                    )
            if not np.isnan(six[0]).all():
                np.testing.assert_array_equal(flag[r][~np.isnan(six[0])], e.out_of_band[~np.isnan(six[0])])
            compared += int(np.isfinite(six[0]).sum())
    assert compared > 700 or choice == 'femur lost' and compared == 0


def test_the_page_checks_itself_against_the_saved_results(fitted):
    page, python = fitted
    assert page['check'].count('repeats the saved Python results') == 1
    body = next(iter(page['bodies']))
    summary = page['bodies'][body]['as_recorded all']['summary']
    table = pd.concat([e.table() for e in python[body, 'all'].estimates['row_A'] if e.holds == 2])
    assert summary['rmse'][-1][0] == pytest.approx(np.sqrt(np.nanmean(table['flexion_deg'] ** 2)), abs=1e-3)
    assert page['bodies'][body]['as_recorded femur lost']['summary']['missing'] == [1.0] * 7
