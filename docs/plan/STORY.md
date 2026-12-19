# The story: what does the skin tell us about the bone?

> **SYNTHETIC. ASSUMED artefact amplitudes, not measured. TRACKING-ONLY (oracle reference-hold calibration, simulator holds with true bone poses). Research prototype, not clinically valid.**

## The question

Tattoos on the thigh and shin, tracked by one camera, give the motion of the skin. The surgeon needs the motion of the tibia relative to the femur. This work asks: **what does the skin tell us about the bone, and what beats it?** "What beats it" means a few static holds where the bone pose is measured directly, and a prior learned from a population of simulated bodies.

## The limit

A Kabsch fit sees only how the tattoos move relative to each other. When all the skin on a bone slides together, the cluster moves rigidly and the fit takes that slide for bone motion. No method that uses only the shape of the cluster can see this shared slide. Holds see it, because they measure the bone itself, but only at the angles where they are taken.

## Findings so far

Source: the M8c run on 32 SKEL bodies per dataset, 4-fold split by body (`docs/plan/M8C_RESULT.md`, command and table in `PROGRESS.md` M8c, `output/calibrated_kabsch/consistency_dof/table.csv`).

1. **One hold at 90 deg removes most of the simulated error.** Flexion RMSE at consistency 0 drops from 2.45 to 3.46 deg (plain Kabsch) to 0.73 to 1.10 deg with the reference hold plus one hold at 90 deg (hip_driven, linear_rigid, nonlinear_flexion). Hysteresis is the exception: 2.98 to 2.06 deg.
2. **With no extra hold, the population prior removes most of the error all simulated bodies share.** A control with all skin-slide models switched off shows this shared error comes mainly from the SKEL body model's skin deformation (Kabsch 4.4 deg flexion RMSE, prior 0.43 deg). Whether real legs share such a pattern is untested. With one or more holds, the result does not depend on the error source: holds remove most of the error, and no flexion-based correction removes the rest.
3. **The error left between holds does not depend on knee angle alone.** The oracle floor, a per-body best correction curve over flexion fitted with truth (CALIB_ORACLE, a reference, never a result), still leaves 0.62 to 1.98 deg flexion RMSE at consistency 0.
   The oracle floor is fitted in pose space (the bone twist), so it can sit above holds only in angle error; M13's angle-space floor replaces it.
4. **So the limit is the slide shared by all observed skin on a bone.** The open question is whether anything observable, beyond knee angle, tracks that slide.

## Next: E10, does skin deformation carry bone information?

From the tattoos only (never truth), per frame and bone: stretch along and around the leg, shear, out-of-plane bending, the Kabsch residual and the direction of motion. We test four arms on the same holds and bodies: holds only, the prior on knee angle, the prior plus deformation, and the prior plus deformation plus direction of motion. Three controls check the result:
- On purely rigid slide, deformation must give no gain.
- With deformation shuffled between frames, the gain must vanish.
- On the hysteresis family, direction of motion must help.

The clear-win rule decides against the prior on knee angle alone.

## Next: E11, a real-leg pilot

We record 1 to 3 volunteers with the D456 camera, tattoos or stickers, and pointer touches on the bones at six knee angles. Some angles serve as holds and the rest as hidden truth, rotated through every assignment. We compare holds only against the prior, per DOF. This is the only step that leaves simulation.

## Caveats

- **SYNTHETIC.** Every number above comes from simulated skin on SKEL bodies.
- **ASSUMED amplitudes.** The artefact amplitudes and the population consistency are assumptions. The gains scale with them.
- **TRACKING-ONLY.** The calibration is the oracle at the reference hold, and the holds carry true bone poses. Real touches add noise.
- **The generator decides the link** between deformation and slide in E10. A gain there shows the method can use such a link, not that real skin has one. E11, and E9 if the data arrives, are the checks against real legs.
- **SKEL skin is not skin.** A SKEL skin vertex is a point on a fitted surface, not a material point of skin like a tattoo. Its motion under skinning is shared by all simulated bodies; real skin may not share it.
- Small numbers: 8 bodies per family.
