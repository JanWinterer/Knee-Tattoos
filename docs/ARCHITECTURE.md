# How the code is built

One tattoo recording goes in, the pose of the tibia relative to the femur comes out, frame by frame. Everything else in
this repository makes test data for that step, learns a correction for it, measures its error, or draws the result.

## From a recording to knee angles

```
tattoo positions per frame          data/trial.py        Trial (real, rendered or simulated)
        |
calibration at a still pose         core/calibration/    P0: where each tattoo was, B0: where each bone was
        |
rigid fit per segment (Kabsch)      core/segment_fit.py  optional robust fit: core/robust/
        |
knee pose, first estimate           core/estimate.py     T_FT, six clinical values (core/knee_angles.py)
        |
learned correction (optional)       core/correction/     bone pose @ exp(correction(flexion)), with a 95 % band
        |
knee pose and flags per frame       pipeline.py, correction_run.py write it to a folder
```

The skin slides over the bone, so the rigid fit is wrong by an amount that grows with flexion. The correction learns this
error from many simulated bodies (the prior) and from K extra calibration holds of the one patient.

## Learning and testing the correction

```
sim/ + configs/datasets/     bodies, motions, skin artefacts     generate      -> output/.../datasets/<name>/
  sim/skin_cover.py          keeps the bone under the skin: moves skin only, never bone or truth
  sim/fitted_skin.py         the second skin model, fitted to measured legs, on top of skin_cover (docs/SKIN_MODELS.md)
learning/                    prior, tuning, noise, one model     fit           -> outputs/models/<name>/
experiments/evaluate.py      the loop: fold -> body -> method, K
experiments/runner.py        all methods and K of one config     experiment run -> outputs/experiments/<name>/<hash>/
evaluation/                  error measures, bands, coverage
viz/knee_viz/                figures and pages from saved files
```

`evaluate(folds, methods)` in `experiments/evaluate.py` is the only place where methods meet test bodies. The runner, the
viewer files and the studies all read its results. A body is never in the training and the test part of one fold.

An experiment config with a `stress` key disturbs the tracking of the test bodies (`experiments/stress.py`: extra camera
noise, missing tattoos, outliers, fewer tattoos). The training data stays as it is, so the results say what happens when a
method meets worse tracking than it was made for.

## The demo page

```
experiments/viewer_predictions.py   held-out estimates of every body, every frame; tattoos and priors  \
sim/body_view.py                    skin and bone meshes of every body                                  }  viewer-files -> output/.../viewer/<dataset>/
outputs/experiments/<name>/<hash>/  the saved tables of the runner
        |
knee_viz/results.py                 the tables behind the tabs
knee_viz/viewers/explorer.py        all of it as one payload, compressed per body; estimates.py: errors of the saved estimates
knee_viz/viewers/placements.py      the tattoos and priors of every placement on the page
templates/explorer.html + static/explorer/   app.js (selectors, values), fit.js (the fit in the page), scene.js (3D), results.js (tabs), plot.js, unpack.js
```

`python -m knee_viz explorer` writes one HTML file. A tab without saved results says "Not shown"; a
before/after tab (`TWINS` in `results.py`) appears only when the run has both datasets.

With the standard placement and every tattoo on, the page shows the estimates saved by Python. For another placement, or
with a tattoo switched off, `static/explorer/fit.js` fits in the browser: Kabsch, holds only, and prior plus holds, with
their bands and flags. This is the only place where a method is written a second time. It is checked twice: the page
compares itself with the saved errors of the body shown and warns if they differ, and `viz/tests/viewers/test_fit_browser.py`
compares it with Python frame by frame, also with tattoos switched off. A change to the fit, the correction or the bands
must change `fit.js` too; that test fails otherwise.

The hip is an optional second input. Thigh skin also moves when the hip bends, and a correction over the knee angle alone
cannot follow that. `core/correction/hip.py` has the parts over (knee, hip): the angle from the thigh's pose since the
reference hold, the band, the basis and the surface through the holds. An angle is then a row (knee, hip) instead of a
number, and the same posterior, residual and tuning code runs on it. The methods are `holds_hip` and `prior_hip`. Their
holds and training motion come from a second dataset of the same bodies and tattoos (config key `layout_from`), read with
`folds.add_hip`; today's methods never see it. The commands `fit` and `estimate` and the stress tests do not know the hip.

The correction is learned for one placement: its target is the step from the Kabsch bone to the true one, and that depends
on where the tattoos sit. So every placement on the page has its own prior. The experiment `placement_shift` measures what
happens without that. Switching tattoos off never trains again.

## Calibrating a leg with a wand

Everything above takes the bone pose at a hold from the simulator, at fixed poses. `wand_calibration/` does the whole
procedure instead: points touched on the bones, at any holds, from any source, then tracking.

```
landmarks.py         the anatomical landmarks of the opened knee, and where they are on a mesh
sources/             labelled points, tattoos and the scan of the bones: simulator.py, files.py -> recording.py
frames.py            the bones at every hold: the scan laid onto the touched points
correction.py        the skin error between the holds
run.py               the procedure from its settings (procedure.py) to the result; sweeps over one setting
server.py, page/     the local demo, `make demo-wand`: every run is computed when it is asked for
```

It is a package on top: it uses the estimator and the simulator, and nothing imports it. Settings, file formats and
results: `wand_calibration/README.md`.

## Packages

| Package | Holds | May import |
|---|---|---|
| `core/` | the method: calibration, fit, knee angles, correction | core |
| `data/` | trials, datasets, run folders, configs that extend another one | core, paths |
| `sim/` | bodies, motions, artefacts, tattoo placement, dataset generation | core, data, parallel, paths |
| `learning/` | what training needs: `holds.py`, `folds.py`, `fit_population.py`, `residual.py`, `tuning.py`, `noise.py`, `fit_model.py` | core, data, paths |
| `evaluation/` | error tables, knee-angle bands, change errors, coverage, policy per DOF | core, data |
| `experiments/` | methods, configs, splits, the loop, stress tests, the runner; finished studies in `studies/` | core, data, evaluation, learning, parallel, paths |
| `commands/` | one file per command of `python -m calibrated_kabsch` | everything above |
| `viz/knee_viz/` | plots, pages (`viewers/`, `templates/`, `static/`), one file per command | core, data, evaluation, paths |
| `wand_calibration/` | the calibration from touched points, its commands and its demo tab | core, data, sim, parallel, paths; from `knee_viz` only the shared page parts |

`tests/test_architecture.py` in every package enforces the last column. Two rules follow from it: the estimator can never
see the truth, and Python figures can never compute a new result.

## Add something

| To add | Do this |
|---|---|
| a correction method | one file in `experiments/methods/` with `METHOD = Method(name, label, fit, estimate)`, one line in its `__init__.py`; then name it in a config |
| an experiment | one JSON in `configs/experiments/` (datasets, split, K, methods); `experiment dry-run <file>`, then `experiment run <file>` |
| a stress test | one function and one line in `STRESSES` (`experiments/stress.py`); then name it with its levels under `stress` in a config |
| a method on the demo page | its line in `SAVED_AS` (`experiments/viewer_predictions.py`) and in `METHODS` and `SAVED_AS` (`viz/knee_viz/viewers/estimates.py`), and in `static/explorer/fit.js`; then `viewer-files` again |
| a tattoo placement on the demo page | a dataset config that extends the main one and changes `placement` only; `generate`, then `viewer-files --only predictions`; one line in `PLACEMENTS` (`viz/knee_viz/commands/explorer.py`) |
| the hip methods on the demo page | a dataset config that extends the placement's one with `motions` `hip_holds`, `knee_hip` and `layout_from`; `generate`, then `viewer-files --dataset <placement> --hip <it>`. Every placement on one page needs it, or none |
| a tab on the demo page | a table in `knee_viz/results.py`, a line in `result_tables` (`viewers/explorer.py`), an entry in `TABS` (`static/explorer/results.js`) |
| a dataset variant | one JSON in `configs/datasets/` with `extends` and only what differs (e.g. `skin_scale`, `mixes`, `skin_cover`, `fitted_skin`); then `generate --config <file>` |
| a skin model on the demo page | its datasets and experiment configs, then one entry in `SKIN_MODELS` (`viz/knee_viz/commands/explorer.py`), a colour in `explorer.css` and a findings file |
| a skin artefact or a recording error | one file in `sim/artefacts/` with `FAMILY`, one line in `registry.py`, one JSON in `configs/artefacts/` whose notes say ASSUMED |
| a rigid fit | one entry in `FITTERS` (`core/segment_fit.py`); outlier handling: `core/robust/` |
| a real calibration | one file in `core/calibration/`, one entry in `CALIBRATIONS` (`pipeline.py`) |
| a data source (phantom, OptiTrack) | one module in `data/` that returns a `Trial`, one kind in `scripts/make_trial.py` |
| a source of touched points, a point on a bone, an example leg, a step of the calibration film | `wand_calibration/README.md`, "Change it" |
| a command | one file in `commands/` with `HELP`, `add_arguments`, `run`, one line in its `__init__.py` |
| a figure or page | `viz/knee_viz/`; it reads saved files only |

New code gets tests in the mirrored folder. A new top-level package also needs a line in `tests/test_architecture.py`.

## Names in saved files

Saved results are found by the hash of their config, so these ids stay as they are. Pages and tables show readable names.

| Id | Meaning |
|---|---|
| `kabsch` | rigid fit only, no correction |
| `holds_only` | correction interpolated between the patient's K extra holds, no prior |
| `row_A` (in viewer files `prior_A`) | the main method: prior from all artefact families plus K holds |
| `row_B` | the same with a prior from the body's own family: an upper bound, not usable in practice |
| `prior_spline`, `prior_spline_untuned` | earlier forms of the prior, kept for comparison |
| `oracle_floor`, `oracle_angle` | fitted with the truth: the best any correction of this form could do, never a result |
| K | extra calibration holds besides the reference hold at 0 deg |
| `c00`, `c05`, `c09` | ASSUMED share of the skin slide that all bodies have in common: 0, 0.5, 0.9 |

## Checks

`make check-fast` while working, `make check` before a commit. `make regression` compares the estimator with recorded
outputs, bit for bit on a Mac. Config hashes (`tests/experiments/data/config_hashes.json`) and viewer data
(`viz/tests/viewers/golden/`) are pinned the same way.
