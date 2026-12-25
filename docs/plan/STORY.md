# The story: what does the skin tell us about the bone?

> **SYNTHETIC. ASSUMED artefact amplitudes, not measured. TRACKING-ONLY (oracle reference-hold calibration, simulator holds with true bone poses). Research prototype, not clinically valid.**

## The question

Tattoos on the thigh and shin, tracked by one camera, give the motion of the skin. The surgeon needs the motion of the tibia relative to the femur. This work asks: **what does the skin tell us about the bone, and what beats it?** "What beats it" means a few static holds where the bone pose is measured directly, and a prior learned from a population of simulated bodies.

## The limit

A Kabsch fit sees only how the tattoos move relative to each other. When all the skin on a bone slides together, the cluster moves rigidly and the fit takes that slide for bone motion. No method that uses only the shape of the cluster can see this shared slide. Holds see it, because they measure the bone itself, but only at the angles where they are taken.

## Findings so far

Source: 32 SKEL bodies per dataset with the strict tattoo placement (council site rules, two cameras), 4-fold split by body, test bodies only, exam and random motions, consistency 0 (`skel_pop32_strict_c00`): the M13b step 4 run (`docs/plan/M13B_OLD_VS_STRICT.md`, command in `docs/archive/PROGRESS_M0_M15.md` M13b) and the step 5b control and the coverage numbers (both pooled over every test motion). The old-layout numbers of M8c are in `docs/plan/M8C_RESULT.md`; the conclusions hold on both layouts.

1. **One hold at 90 deg removes most of the simulated error.** Flexion RMSE drops from 4.77 to 5.99 deg (plain Kabsch) to 0.67 to 1.14 deg with the reference hold plus one hold at 90 deg (hip_driven, linear_rigid, nonlinear_flexion). Hysteresis is the exception: 4.83 to 2.17 deg.
2. **With no extra hold, the population prior removes most of the error all simulated bodies share.** A control with all skin-slide models switched off shows this shared error comes mainly from the SKEL body model's skin deformation (Kabsch 4.4 deg flexion RMSE, prior 0.43 deg). Whether real legs share such a pattern is untested. With one or more holds, the result does not depend on the error source: holds remove most of the error, and no flexion-based correction removes the rest.
3. **No correction over knee angle removes the rest.** The angle-space oracle floor, a per-body best curve over flexion fitted to the errors with truth (CALIB_ORACLE, a reference, never a result), still leaves 0.57 to 2.11 deg flexion RMSE. Holds only come within 0.06 to 0.54 deg of it with one hold and 0.05 to 0.14 deg with two.
4. **So the limit is the slide shared by all observed skin on a bone.** The open question is whether anything observable, beyond knee angle, tracks that slide.

## Conclusion on the leg model

> **Status: tested, not built.** The repair below ran in a temporary test outside the repo (2026-12-25, code at `729b200`, dataset `skel_pop32_strict_c00` only). Its scripts are not in the repo. All other numbers in this document, and the demo page, still come from the unrepaired dataset.

**Conclusion.** In the current dataset the true bone often lies outside the skin, which no real leg allows. A small repair that moves only the skin keeps the bone inside and brings the shin tissue close to published values. The method's typical flexion and varus errors stay about the same, and its worst errors shrink. On this dataset the main findings therefore do not depend on the defect. The repaired leg is a plausible test leg, not an anatomically or clinically valid one.

**What was wrong.** The bone was outside the skin in 94 % of the 2,848 frames checked, by up to 65 mm. There are two causes:
- *SKEL itself:* the front of the tibia is outside the skin even when standing, 5 mm on the average male body and 12 mm on the average female body.
- *Our skin-slide model:* it moves the skin of a whole segment as one rigid piece that turns about the knee, with no limit, so a small tilt pushes the skin through the bone near the ankle.

**What is changed on top of SKEL.** SKEL's model files, its bones, the true knee pose and the mesh structure stay as they are.

| Step | Today | With the repair |
|---|---|---|
| Body shape and sex | SKEL's own shape values, drawn at random | same |
| Knee motion | SKEL bends the knee; we add the other five movements by moving the lower leg as one rigid piece | same |
| Skin at rest | as SKEL gives it | pushed out smoothly where less than 5 mm covers the bone |
| Skin slide | rigid, in any direction, no limit | along the skin surface, limited to about 25 mm (thigh) and 15 mm (shank) |
| Last check | none | less than 3 mm over the bone: a small extra push (15 % of the frames) |

**Why this repair**
1. *Smallest change that solves the problem.* Moving or reshaping bones would change the truth we measure against. Moving skin does not.
2. *It works.* No bone point was outside the skin in the frames checked; the thinnest tissue left was 2.8 mm.
3. *It agrees better with public data.* Tissue about 2 cm below the tibial tuberosity (site located automatically, so approximate) has a median of 12.4 mm in men and 14.2 mm in women, before 7.1 and 0.0 mm. A CT study gives 9.3 to 12.1 mm and 15.7 to 19.2 mm at BMI 20 to 29 ([PMC12698152](https://pmc.ncbi.nlm.nih.gov/articles/PMC12698152/)). The slide limits are the largest marker movements measured in 19 knee patients while walking ([Barré 2015](https://doi.org/10.1016/j.jbiomech.2015.04.007)).
4. *It does not flatter the method.* Plain Kabsch does not get easier on varus, and internal/external rotation gets slightly worse.

RMSE per body, deg, 32 bodies, 4-fold split, all three motions, tattoos on the same skin spots:

| Method | DOF | Today, median (worst body) | Repaired, median (worst body) |
|---|---|---|---|
| Kabsch | flexion | 4.62 (12.22) | 4.15 (10.65) |
| Kabsch | varus | 5.33 (10.51) | 5.93 (12.47) |
| Prior + 2 extra holds | flexion | 0.64 (5.00) | 0.57 (2.70) |
| Prior + 2 extra holds | varus | 1.07 (4.22) | 1.05 (3.02) |
| Prior + 2 extra holds | internal/external rotation | 1.50 (3.43) | 1.81 (3.55) |

**What stays inaccurate.** There is no patella, the femur and tibia overlap by about 6 mm at rest (two bodies checked), and the knee motions and slide patterns are assumed. The 5 mm and 3 mm minimums are our choice. In a few bodies the tattoo cluster still turns more on the bone (up to 16 deg RMS about one axis) than the 1.2 to 8.1 deg published for walking. We accept this: the leg has to test the method, not replace anatomy.

**Still open.** Consistency 0.5 and 0.9, the stress test and the uncertainty bands were not run on the repaired leg. If tattoos are placed again on the repaired skin, one body (`skel_017`) fits only 4 of the 6 shank tattoos the rules require. Keeping today's spots avoids this, but the camera view of those spots has not been checked again.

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
- **Uncertainty bands.** The 95 % band covers 93 to 97 % of test frames; the 68 % band is too wide on consistency 0 (80 to 85 % from one hold on) because the errors have heavy tails. The bands are not calibrated per family.
- Small numbers: 8 bodies per family.
