# Two skin models

> **SYNTHETIC. Skin movement ASSUMED for the simulated legs. TRACKING-ONLY (oracle reference-hold calibration, simulator holds with true bone poses). Research prototype, not clinically valid.**

The simulated legs exist with two kinds of skin. Everything else is the same in both: bodies, bones, true motion, tattoo spots, camera noise and the repair that keeps the bone under the skin (`sim/skin_cover.py`).

| | Original | Fitted to measured legs |
|---|---|---|
| Role | the default; every number in `docs/plan/STORY.md` | a second opinion |
| Dataset setting | none (`skin_cover` only) | `fitted_skin` (`sim/fitted_skin.py`), on top of `skin_cover` |
| Datasets | `skel_pop32_covered_*`, `skel_pop32_hip_*` | `skel_pop32_fitted_*`, `skel_pop32_fitted_hip_*` |
| Experiments | `e0_covered*`, `stress_covered`, `placement_shift` | `e0_fitted*`, `stress_fitted`, `placement_shift_fitted` |
| Demo page | `outputs/viz/demo_skel.html`, teal | `outputs/viz/demo_skel_fitted.html`, brown |

**Never compare a number of one model with a number of the other without naming both.** A smaller error on one of them does not make that model better or the method better: the skin is a different one. Each prior is trained on its own skin model and does not carry over.

`make demo-skel` builds both pages. The button "Skin model" switches between them and keeps the view.

## What the fitted model changes

1. **SKEL's own skin movement on the bone is scaled per direction.** Thigh: sideways 0, forward 0, along the bone 1. Shank: sideways 0.36, forward 0.40, along the bone 0. In the original all are 1. Skin that SKEL gives mostly to one bone follows that bone alone; over the knee the two change over smoothly.
2. **The slides that follow the joint angles are larger.** Thigh 1 to 2 times, shank 1 to 1.5 times. Each leg draws its own size, so some legs slide as before and some twice as much.
3. **The slide that follows the knee speed is small.** 0.17 times the original and at most 2 mm. The legs that had only this slide (a quarter of them) now also get a slide that follows the joint angles.

SKEL's files are untouched, as in the original model. Only skin vertices move.

## Why these numbers

Skin markers and true bone poses of real legs are public: Cereatti et al., Journal of Biomechanics 2017, doi 10.1016/j.jbiomech.2017.02.004. The simulated legs made the same movements, with virtual markers in the same places. The score is the energy score of the marker movement on the bone, in mm; smaller is closer to the measured legs, and too much, too little, the wrong direction and the wrong spread all cost.

| Skin | Thigh | Shank |
|---|---|---|
| glued to the bone | 13.4 | 8.4 |
| SKEL's skin without any slide | 15.2 | 11.5 |
| **original** | **12.6** | **9.5** |
| fitted, slides as large as in the original | 8.9 | 7.8 |
| fitted, every leg with the largest slides | 8.1 | 7.8 |

Mean over five groups: the two body donors together, and four living people. The fitted numbers were each time taken from the other people only, never from the person scored. The model in this repo lies between the last two rows.

@@REPO@@

- Better than the original in all six thigh recordings and equal or better in all five shank recordings.
- The size of the speed slide is set by hand, not fitted: at 30 deg/s real thigh skin trails by 0.1 to 0.9 mm per axis, the original model's by 0.6 to 1.7 mm.
- The larger slides are a range, not one number: on the shank the two sizes score the same.

The scripts of this check and the measured files are not in the repo (no licence terms were found in the files).

**What this does not show**

- One person per recording, six recordings, two of them body donors. Enough to find large mistakes, not enough to set amplitudes. The factors are ASSUMED for any other leg.
- On the donor's shank, skin glued to the bone is still closest (2.1 mm; fitted 6.1 mm). A passive leg moves less than that of a living person, and a patient under anaesthesia is passive.
- The factors describe the data. They are no theory of how skin moves.
- Skin markers are not tattoos, and the measured bodies are not our simulated bodies.

## The limit

The limit is the same with both skin models: when all the skin on a bone slides together, the tattoos keep their shape and the fit takes the slide for bone motion. What the fitted model changes is **how much** of the error comes from where. Less of it is a pattern all bodies share, so the learned prior has less to learn. More of it follows the knee angle, so holds remove more of it.

## About the numbers

RMSE over 32 test bodies and every motion of the page, 4-fold split by body, tattoos at the medium placement unless it says otherwise. "Original" is the other skin model on the same bodies and motions.

## Findings so far

@@FINDINGS@@

## Make it again

```bash
for d in c00 close high very_high spread sta_off hip_c00 hip_close hip_high hip_very_high hip_spread; do
  .venv/bin/python -m calibrated_kabsch generate --config configs/datasets/skel_pop32_fitted_$d.json
done
```

Then the viewer files, the experiments and `make demo-skel`, as in the README, "Demo". Times are in `docs/plan/PROGRESS.md`, M15f.

To try other factors, copy a dataset config, change `fitted_skin` and give it a new name. The page takes a further skin model as one more entry in `SKIN_MODELS` (`viz/knee_viz/commands/explorer.py`).
