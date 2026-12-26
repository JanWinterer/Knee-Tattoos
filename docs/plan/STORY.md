# The story: what does the skin tell us about the bone?

> **SYNTHETIC. ASSUMED artefact amplitudes, not measured. TRACKING-ONLY (oracle reference-hold calibration, simulator holds with true bone poses). Research prototype, not clinically valid.**

## The question

Tattoos on the thigh and shin, tracked by one camera, give the motion of the skin. The surgeon needs the motion of the tibia relative to the femur. This work asks: **what does the skin tell us about the bone, and what beats it?** "What beats it" means a few static holds where the bone pose is measured directly, and a prior learned from a population of simulated bodies.

## The limit

A Kabsch fit sees only how the tattoos move relative to each other. When all the skin on a bone slides together, the cluster moves rigidly and the fit takes that slide for bone motion. No method that uses only the shape of the cluster can see this shared slide. Holds see it, because they measure the bone itself, but only at the angles where they are taken.

## About the numbers

The numbers use the exam and random motions; the tabs of the demo page use every motion unless they say otherwise.

## Findings so far

Source: 32 SKEL bodies per dataset with the strict tattoo placement (council site rules, two cameras) and the bone kept under the skin (`skel_pop32_covered_c00`, consistency 0; see the conclusion on the leg model below), 4-fold split by body, test bodies only, exam and random motions: `python -m calibrated_kabsch experiment run configs/experiments/e0_covered.json`. The control: `e0_covered_sta_off.json`, every motion. The numbers before the skin repair are in `docs/plan/M13B_OLD_VS_STRICT.md`, those of the first layout in `docs/plan/M8C_RESULT.md`; the conclusions hold on all three. Finding 5: all three motions, `placement_shift.json` and the viewer files of the five datasets `skel_pop32_covered_{c00,close,high,very_high,spread}`. Finding 6: the same viewer files, made with `--hip skel_pop32_hip_*`.

1. **One hold at 90 deg removes most of the simulated error.** Flexion RMSE drops from 4.13 to 5.96 deg (plain Kabsch) to 0.59 to 0.95 deg with the reference hold plus one hold at 90 deg (hip_driven, linear_rigid, nonlinear_flexion). Hysteresis is the exception: 4.39 to 1.42 deg.
2. **With no extra hold, the population prior removes most of the error all simulated bodies share.** A control with all skin-slide models switched off shows this shared error comes mainly from the SKEL body model's skin deformation (Kabsch 4.29 deg flexion RMSE, prior 0.43 deg). Whether real legs share such a pattern is untested. With one or more holds, the result does not depend on the error source: holds remove most of the error, and no flexion-based correction removes the rest.
3. **No correction over knee angle removes the rest.** The angle-space oracle floor, a per-body best curve over flexion fitted to the errors with truth (CALIB_ORACLE, a reference, never a result), still leaves 0.45 to 1.41 deg flexion RMSE. Holds only come within 0.01 to 0.35 deg of it with one hold and 0.02 to 0.11 deg with two.
4. **So the limit is the slide shared by all observed skin on a bone.** The open question is whether anything observable, beyond knee angle, tracks that slide.
5. **The prior fits only the tattoo placement it was trained on; one hold makes up for that.** Without an extra hold, the prior of the standard placement makes flexion worse than plain Kabsch when the tattoos sit near the knee (8.26 against 5.36 deg) or very high (5.81 against 2.94 deg). A prior trained on the same placement helps (3.72 and 2.25 deg). From one hold on, the choice of prior changes the flexion RMSE by at most 0.05 deg. Tattoos spread along the whole bone do best with one hold (0.70 deg; standard 0.92, near the knee 1.52), but they lie outside the surgical sites.
6. **When the hip moves on its own, the correction must know the hip angle, and the holds must vary it.** Thigh skin follows the hip too. In a motion where knee and hip bend independently, prior plus four holds over the knee angle alone leaves 0.94 deg flexion, 3.27 deg varus and 4.84 deg rotation RMSE. With the hip as a second input and holds that vary it, the same number of holds leaves 0.61, 0.97 and 1.27 deg. With the tattoos very high on the thigh, flexion falls from 5.01 to 0.76 deg. The 95 % band of varus holds the truth in 60 % of the frames without the hip and in 98 % with it. In the usual motions little changes (flexion 0.87 and 0.86 deg). With few holds the prior matters here: with one extra hold, varus is 3.52 deg for holds only and 1.70 deg for the prior over both angles.

## Conclusion on the leg model

> **Status: built** (`sim/skin_cover.py`, dataset setting `skin_cover`). The datasets `skel_pop32_covered_*` have it, and the demo page and the findings above use them. The legs without it (`skel_pop32_strict_*`) and their results are kept.

**Conclusion.** In the first version of the simulated leg the true bone often lay outside the skin, which no real leg allows. A small repair that moves only the skin keeps the bone inside and brings the shin tissue close to published values. The method's typical flexion and varus errors stay about the same, and its worst errors shrink. The main findings therefore do not depend on the defect. The repaired leg is a plausible test leg, not an anatomically or clinically valid one.

**What was wrong.** The bone was outside the skin in 97 % of the 8,992 frames of the three motions, by up to 60 mm, and at some point in all 32 bodies. There are two causes:
- *SKEL itself:* the front of the tibia is outside the skin even when standing, 5 mm on the average male body and 12 mm on the average female body.
- *Our skin-slide model:* it moved the skin of a whole segment as one rigid piece that turns about the knee, with no limit, so a small tilt pushed the skin through the bone near the ankle.

**What is changed on top of SKEL.** SKEL's model files, its bones, the true knee pose, the mesh structure and the skin spots of the tattoos stay as they are.

| Step | Before | With the repair |
|---|---|---|
| Body shape and sex | SKEL's own shape values, drawn at random | same |
| Knee motion | SKEL bends the knee; we add the other five movements by moving the lower leg as one rigid piece | same |
| Skin at rest | as SKEL gives it | pushed out smoothly where less than 5 mm covers the bone |
| Skin slide | rigid, in any direction, no limit | along the skin surface, limited to about 25 mm (thigh) and 15 mm (shank) |
| Last check | none | less than 3 mm over the bone: a small extra push. Bone still outside: the generation stops |

**Why this repair**
1. *Smallest change that solves the problem.* Moving or reshaping bones would change the truth we measure against. Moving skin does not.
2. *It works.* No bone point is outside the skin in any of the 8,992 frames; the thinnest tissue left is 2.95 mm. The two cameras still see the tattoos: at most 68.6 deg from the skin normal (before: 68.0), above 60 deg in 0.33 % of the sightings (before: 0.06 %).
3. *It agrees better with public data.* Tissue about 2 cm below the tibial tuberosity (site located automatically, so approximate) has a median of 12.4 mm in men and 14.2 mm in women, before 7.1 and 0.0 mm. A CT study gives 9.3 to 12.1 mm and 15.7 to 19.2 mm at BMI 20 to 29 ([PMC12698152](https://pmc.ncbi.nlm.nih.gov/articles/PMC12698152/)). The slide limits are the largest marker movements measured in 19 knee patients while walking ([Barré 2015](https://doi.org/10.1016/j.jbiomech.2015.04.007)).
4. *It does not simply make the test easier.* Flexion does get easier (plain Kabsch 5.55 to 5.03 deg, prior + 1 hold 1.25 to 0.92 deg). Plain Kabsch gets harder on varus (5.95 to 6.89 deg), and internal/external rotation after the holds gets worse (1.89 to 2.20 deg). The uncertainty band is a little less forgiving under bad tracking: with 2 mm of extra camera noise it holds the truth in 64 % of the frames, before 75 %.

RMSE per body, deg, 32 bodies, 4-fold split, all three motions, tattoos on the same skin spots:

| Method | DOF | Before, median (worst body) | Repaired, median (worst body) |
|---|---|---|---|
| Kabsch | flexion | 4.62 (12.22) | 4.14 (10.65) |
| Kabsch | varus | 5.33 (10.51) | 5.93 (12.47) |
| Prior + 2 extra holds | flexion | 0.64 (5.00) | 0.57 (2.70) |
| Prior + 2 extra holds | varus | 1.07 (4.22) | 1.05 (3.01) |
| Prior + 2 extra holds | internal/external rotation | 1.50 (3.43) | 1.81 (3.55) |

Source: `experiment run configs/experiments/e0_covered.json` (832 s, commit `093660f`), which holds both versions of the legs. The numbers in the text above it are pooled over all frames. At consistency 0.5 and 0.9 prior + 1 hold changes the same way: better in flexion and varus, worse in internal/external rotation. Plain Kabsch on varus gets harder at 0.5 and slightly easier at 0.9 (tab "Bone under the skin").

**What stays inaccurate.** There is no patella, the femur and tibia overlap by about 6 mm at rest (two bodies checked), and the knee motions and slide patterns are assumed. The 5 mm and 3 mm minimums are our choice. In a few bodies the tattoo cluster still turns more on the bone (up to 16 deg RMS about one axis) than the 1.2 to 8.1 deg published for walking. We accept this: the leg has to test the method, not replace anatomy.

**Still open.** The tissue values below the tuberosity and the cluster rotations come from a one-off check, not from a command in the repo. If tattoos were placed again on the repaired skin, one body (`skel_017`) would fit only 4 of the 6 shank tattoos the rules require; that is why the spots stay. An ortho resident has not looked at the repaired leg yet.

## Next: E10, does skin deformation carry bone information?

From the tattoos only (never truth), per frame and bone: stretch along and around the leg, shear, out-of-plane bending, the Kabsch residual and the direction of motion. We test four arms on the same holds and bodies: holds only, the prior on knee angle, the prior plus deformation, and the prior plus deformation plus direction of motion. Three controls check the result:
- On purely rigid slide, deformation must give no gain.
- With deformation shuffled between frames, the gain must vanish.
- On the hysteresis family, direction of motion must help.

The clear-win rule decides against the prior on knee angle alone.

The main E10 dataset puts each tattoo on its bone (no SKEL skin deformation) and adds the four slide families, because SKEL skin deformation is shared by all simulated bodies and would confound the test.

## Next: E11, a real-leg pilot

We record 1 to 3 volunteers with the D456 camera, tattoos or stickers, and pointer touches on the bones at six knee angles. Some angles serve as holds and the rest as hidden truth, rotated through every assignment. We compare holds only against the prior, per DOF. This is the only step that leaves simulation.

## Caveats

- **SYNTHETIC.** Every number above comes from simulated skin on SKEL bodies.
- **ASSUMED amplitudes.** The artefact amplitudes and the population consistency are assumptions. The gains scale with them.
- **TRACKING-ONLY.** The calibration is the oracle at the reference hold, and the holds carry true bone poses. Real touches add noise.
- **The generator decides the link** between deformation and slide in E10. A gain there shows the method can use such a link, not that real skin has one. E11, and E9 if the data arrives, are the checks against real legs.
- **SKEL skin is not skin.** A SKEL skin vertex is a point on a fitted surface, not a material point of skin like a tattoo. Its motion under skinning is shared by all simulated bodies; real skin may not share it.
- **A second skin model exists.** Compared with skin markers measured on a few real legs, the skin used here moves too much in some directions and slides too little with the joint angles. `docs/SKIN_MODELS.md` has a second skin model fitted to those legs, with its own datasets, results and demo page. All numbers in this file are from the original skin model.
- **Uncertainty bands.** The 95 % band covers 93 to 97 % of test frames; the 68 % band is too wide on consistency 0 (80 to 85 % from one hold on) because the errors have heavy tails. The bands are not calibrated per family.
- **Placement.** Two things move a thigh tattoo over the bone in the simulation, and they run in opposite directions. The assumed slide grows from the knee towards the hip (mean 2.1 mm near the knee, 4.0 mm medium, 5.2 mm very high). The skin deformation of SKEL is largest near the knee (14.2, 12.8 and 7.4 mm). Neither is measured on real legs at these places. Finding 5 tests the method; it is no advice where to put tattoos. (One-off check of the 32 bodies in the three motions, not a command in the repo.)
- Small numbers: 8 bodies per family.
