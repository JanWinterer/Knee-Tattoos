"""The fit of the explorer page (static/explorer/fit.js) against the Python code, frame by frame: a small dataset is
generated, fitted and tested in Python with every tattoo and with some of them left out; the page fits the same choices in
headless Chrome from its own packed data. A second dataset adds the holds and the motion with the hip moved on its own, and
with them the methods that know the hip. Skips without Chrome."""

import json
from dataclasses import replace
from itertools import takewhile

import numpy as np
import pytest
from browser import element_json, open_page

from calibrated_kabsch.data.dataset import HIP_HOLDS_MOTION, HIP_MOTION, HOLDS_MOTION
from calibrated_kabsch.experiments.evaluate import evaluate, kfold
from calibrated_kabsch.experiments.methods.base import make_eval_body
from calibrated_kabsch.experiments.viewer_predictions import SAVED_AS, WITH_HIP, write_predictions
from calibrated_kabsch.learning.folds import add_hip, body_targets, load_fold_data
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
KS, N_FOLDS, MOTIONS = (0, 1, 2), 2, ('random', HIP_MOTION)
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
  const values = made => Object.fromEntries(names.map(n => [n, {shape: made[n].shape, data: [...made[n].data].map(v => Number.isFinite(v) ? v : null)}]));
  await ready;
  for (const [id, body] of Object.entries(DATA.bodies)) {
    const get = await openBody(body.pack); out[id] = {statuses: body.statuses, runs: body.runs};
    for (const place of DATA.placements) for (const [name, off] of Object.entries(choices)) {
      const fit = new TattooFit(get, body, place, body.tattoos[place.id].segments.map((_, n) => !off.includes(n)));
      out[id][`${place.id} ${name}`] = {summary: fit.summary(['random']), ...Object.fromEntries(Object.keys(body.frames).map(m => [m, values(fit.motion(m))]))};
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
        for motion, t in d.with_hip.trials[body].items()
    }
    targets = body_targets(trials)
    shards = (HOLDS_MOTION, HIP_HOLDS_MOTION)
    usable = {(h.motion, h.index): h for m in shards for h in hold_observations(trials[m], targets[m], m)}
    order, hip_order = (
        [usable[h.motion, h.index] for h in takewhile(lambda h: (h.motion, h.index) in usable, holds)]
        for holds in (d.orders[body], d.with_hip.orders[body])
    )
    return make_eval_body(body, d.family_of[body], targets, order, KS, hip_order=hip_order)


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    """(what the page fitted, what Python fitted: body and choice -> its BodyResult)."""
    root = tmp_path_factory.mktemp('fit_browser')
    config = config_from_dict(SMALL)
    data = generate(config, root / 'small', workers=1)
    second = SMALL | {'name': 'small_hip', 'motions': [HIP_HOLDS_MOTION, HIP_MOTION], 'layout_from': str(data)}
    hip_config = config_from_dict(second)
    hip = generate(hip_config, root / 'small_hip', workers=1)
    d = add_hip(load_fold_data(data, N_FOLDS), hip)
    python = {}
    versions = list(CHOICES.values())
    methods = [*SAVED_AS, *WITH_HIP]
    for fold in evaluate(kfold(d, KS, N_FOLDS), methods, lambda _, body: [without(d, body, off) for off in versions]):
        for i, result in enumerate(fold.bodies):
            python[result.body.body_id, list(CHOICES)[i % len(versions)]] = result
    write_predictions(data, root / 'files' / 'predictions', KS, N_FOLDS, rank_holds=1, hip_folder=hip)
    write_views(config, data, d.bodies, root / 'files' / 'mesh', workers=1)
    write_views(hip_config, hip, d.bodies, root / 'files' / 'mesh', motions=[HIP_MOTION], workers=1)
    html = explorer.write_explorer(explorer.ExplorerInputs(root / 'files'), root / 'page.html')
    html.write_text(html.read_text().replace('</body>', STEPS % json.dumps(CHOICES) + '</body>'))
    dom, errors = open_page(html, '', root / 'profile', virtual_ms=6000)
    assert not errors
    return element_json(dom, 'selftest'), python


def page_array(made: dict, name: str) -> np.ndarray:
    return np.array(made[name]['data'], dtype=float).reshape(made[name]['shape'])


@pytest.mark.parametrize('motion', MOTIONS)
@pytest.mark.parametrize('choice', CHOICES)
def test_the_page_fits_as_python_does(fitted, choice, motion):
    page, python = fitted
    compared = dict.fromkeys((*SAVED_AS, *WITH_HIP), 0)
    for body, data in page['bodies'].items():
        made, result = data[f'as_recorded {choice}'][motion], python[body, choice]
        t = result.body.targets[motion]
        true = t.B_true
        assert [data['statuses'][int(s)] for s in page_array(made, 'status')] == t.status
        rms = np.stack([t.rms_mm[seg] for seg in ('FEMUR', 'TIBIA')])
        np.testing.assert_allclose(page_array(made, 'rms'), rms, atol=0.01)
        error, sd, flag = (page_array(made, name) for name in ('error', 'sd', 'flag'))
        reached = {(m, e.holds) for m, estimates in result.estimates.items() for e in estimates}
        assert len(data['runs']) == 1 + 4 * len(KS)
        for r, (method, k) in enumerate(data['runs']):
            if (method, k) not in reached:  # too few tattoos: no hold can be used
                assert np.isnan(error[r]).all()
                continue
            e = result.of(method, k)[motion]
            six = dof_errors(true, e.bones, t.side)
            np.testing.assert_allclose(error[r, :6], six, atol=0.01, err_msg=f'{body} {method} {k}')
            np.testing.assert_allclose(error[r, 6:], joint_centre_error(true['FEMUR'], e.bones['FEMUR']), atol=0.01)
            ok = ~np.isnan(six[0])
            for i, dof in enumerate(('flexion_deg', 'varus_deg')):
                if method != 'kabsch':
                    np.testing.assert_allclose(sd[r, i][ok], e.predictive_sd[dof][ok], atol=0.01)
            np.testing.assert_array_equal(flag[r][ok], e.out_of_band[ok])
            compared[method] += int(ok.sum())
    assert min(compared.values()) > 100 or choice == 'femur lost' and not any(compared.values())


def test_the_page_checks_itself_against_the_saved_results(fitted):
    page, python = fitted
    assert page['check'].count('repeats the saved Python results') == 1
    body = next(iter(page['bodies']))
    summary = page['bodies'][body]['as_recorded all']['summary']
    run = page['bodies'][body]['runs'].index(['row_A', 2])
    table = python[body, 'all'].of('row_A', 2)['random'].table()
    assert summary['rmse'][run][0] == pytest.approx(np.sqrt(np.nanmean(table['flexion_deg'] ** 2)), abs=1e-3)
    assert page['bodies'][body]['as_recorded femur lost']['summary']['missing'] == [1.0] * 13
