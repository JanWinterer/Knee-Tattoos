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

Mean over five groups: the two body donors together, and four living people. The fitted numbers were each time taken from the other people only, never from the person scored.

The table is from a simplified version of the fitted model. The model exactly as it is in this repo, on 16 of the 32 legs:

| Skin | Thigh | Shank |
|---|---|---|
| original | 12.7 | 9.7 |
| **fitted** | **8.6** | **7.2** |

Its numbers were fitted to these same people, so this second table shows that the code does what it should. It is no test on new people; the first table is.

- The model in the repo is better than the original in all six thigh recordings and all five shank recordings.
- The size of the speed slide is set by hand, not fitted: at 30 deg/s real thigh skin trails by 0.1 to 0.9 mm per axis, the original model's by 0.6 to 1.7 mm.
- The larger slides are a range, not one number: on the shank the two sizes score the same.

The scripts of this check and the measured files are not in the repo (no licence terms were found in the files).

**What this does not show**

- One person per recording, six recordings, two of them body donors. Enough to find large mistakes, not enough to set amplitudes. The factors are ASSUMED for any other leg.
- On the donor's shank, skin glued to the bone is still closest (2.1 mm; fitted 4.6 mm). A passive leg moves less than that of a living person, and a patient under anaesthesia is passive.
- The factors describe the data. They are no theory of how skin moves.
- Skin markers are not tattoos, and the measured bodies are not our simulated bodies.

## The limit

The limit is the same with both skin models: when all the skin on a bone slides together, the tattoos keep their shape and the fit takes the slide for bone motion. What the fitted model changes is **how much** of the error comes from where. Less of it is a pattern all bodies share, so the learned prior has less to learn. More of it follows the knee angle, so holds remove more of it.

## About the numbers

RMSE over 32 test bodies and every motion of the page, 4-fold split by body, tattoos at the medium placement unless it says otherwise. "Original" is the other skin model on the same bodies and motions.

## Findings so far

1. **One hold at 90 deg does the main work here too.** Flexion RMSE falls from 3.06 deg (plain Kabsch) to 0.88 deg with holds only and 0.82 deg with the prior. Original: 5.03, 0.97 and 0.92 deg.
2. **Without an extra hold, the prior hardly helps.** Flexion 3.06 to 2.86 deg, varus 4.50 to 4.09 deg, internal rotation slightly worse (5.08 to 5.30 deg). On the original skin the same prior halves the flexion error (5.03 to 2.42 deg). There it mostly learns a skin movement of the SKEL model that all bodies share: with every slide switched off, Kabsch still has 4.29 deg flexion RMSE on the original skin and 0.72 deg on this one. So the gain of the prior without holds depends on the skin model and is no result to rely on.
3. **After the holds less error is left.** Prior plus two holds: flexion 0.61, varus 0.87, internal rotation 1.70 deg (original 0.86, 1.39, 1.94). A correction over the knee angle cannot get below 0.52 deg flexion (original 0.84). The difference comes from the legs whose slide follows the knee speed, which no hold can see: 0.59 deg here, 1.41 deg on the original skin. On the other legs the error is slightly larger than before (exam and random motions).
4. **When the hip moves on its own, the correction still has to know the hip angle.** Four extra holds, flexion, varus and internal rotation: 1.21, 1.64 and 4.01 deg over the knee angle alone, 0.51, 0.70 and 1.29 deg with the hip. With the tattoos very high on the thigh, flexion falls from 4.79 to 0.59 deg.
5. **From one hold on, the prior may come from another tattoo placement.** The choice of prior then changes the flexion RMSE by at most 0.03 deg. Without an extra hold, the prior of the medium placement makes flexion worse than plain Kabsch when the tattoos sit very high (3.17 against 2.92 deg).
6. **Bad tracking hurts as much as on the original skin.** With 2 mm of extra camera noise, prior plus one hold goes from 0.82 to 1.91 deg flexion (original 0.92 to 1.94).

## Make it again

```bash
for d in c00 close high very_high spread sta_off hip_c00 hip_close hip_high hip_very_high hip_spread; do
  .venv/bin/python -m calibrated_kabsch generate --config configs/datasets/skel_pop32_fitted_$d.json
done
```

Then the viewer files, the experiments and `make demo-skel`, as in the README, "Demo". Times are in `docs/plan/PROGRESS.md`, M15f.

To try other factors, copy a dataset config, change `fitted_skin` and give it a new name. The page takes a further skin model as one more entry in `SKIN_MODELS` (`viz/knee_viz/commands/explorer.py`).
