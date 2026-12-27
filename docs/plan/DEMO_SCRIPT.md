# Demo script

Length: 5 minutes. Follows `docs/plan/STORY.md`. Offline is fine.

Every number is synthetic: SKEL bodies, strict placement, bone kept under the skin, consistency 0 (`skel_pop32_covered_c00`), 32 test bodies, 4-fold split by body. ASSUMED artefact amplitudes, TRACKING-ONLY. All numbers below are on the page (RMSE over every motion). **Headline: flexion.** The knee joint centre and the translations are a diagnostic display (WITHHOLD), never a result.

## Before

- `make demo-skel` (about 40 s) opens `outputs/viz/demo_skel.html`. No SKEL results on the machine: `make demo` (about 1 min, STAND-IN DEMO; its numbers differ, and tabs without data say "Not shown").
- It builds two pages, one per skin model. This script uses the original one, the teal page; the button "Skin model" opens the other, brown one (`docs/SKIN_MODELS.md`). Say which one is on the screen when you name a number.
- The page opens on the median body at the frame where the knee bends most. The address keeps the view, so a reload or a bookmark opens it again.

## Flow (click, then say)

1. **Problem (0:00 to 0:40).** Click: Close-up, Error in 3D ×5, Play. Say: "The tattoos sit on skin, and skin slides over bone. Plain Kabsch (orange) follows the skin, so the slide goes straight into the knee angles."
2. **Limit (0:40 to 1:20).** No click, the leg keeps playing. Say: "When all the skin on a bone slides together, the cluster stays rigid. No method that uses only the cluster's shape can see that shared slide. Holds measure the bone itself, but only at their angles."
3. **Holds (1:20 to 2:00).** Click: tab Error and holds, then K = 1. Say: "One hold at 90 deg cuts flexion RMSE from 5.03 deg (plain Kabsch) to 0.92 deg with prior plus holds, 0.97 deg with holds only. What is left sits near the dashed floor of 0.84 deg, a reference fitted with the truth. No correction over the knee angle removes it."
4. **Prior and control (2:00 to 2:40).** Click: K = 0, then tab No skin artefacts. Say: "With no extra hold, the prior helps: 2.42 instead of 5.03 deg. But with every skin-slide model switched off, Kabsch still has 4.29 deg and the prior 0.43 deg. So the gain comes mainly from SKEL's skin deformation, which all simulated bodies share. Whether real legs share it is untested. From one hold on, the prior adds almost nothing."
5. **Every value of every body (2:40 to 3:20).** Click: K = 2, a body with a large error in "RMSE of every body", then rows of the value table. Say: "All 32 test bodies and six DOFs, frame by frame, rotations and translations in their own groups. Flexion is the number we report, varus with care, internal rotation only as a change. Translations and the joint centre are a diagnostic, not a result."
6. **Bad tracking (3:20 to 4:00).** Click: tab Bad tracking, K = 1, fit Plain, then the stricter line check. Say: "We made the tracking worse on purpose. With 2 mm of extra noise the flexion RMSE grows from 0.92 to 1.94 deg, with 4 mm to 3.57. With half of the sightings missing, 31 % of the frames have no estimate, and the page says so. With 4 tattoos per segment the plain fit is sometimes far off without a warning: 2.71 deg. A stricter check for tattoos on a line brings it to 1.10 deg."
7. **Honest bands (4:00 to 4:25).** Click: tab Uncertainty bands. Say: "On normal tracking the 95 % band holds the truth 94 to 96 % of the time. The 68 % band is too wide, 73 to 79 % from one hold on. Under bad tracking the 95 % band becomes too narrow: 64 % at 2 mm of noise."
8. **January (4:25 to 5:00).** No click. Say: "Week 1: tibia placement fix (tuberosity rule) and the E12 placement stress test, then E10, does skin deformation carry bone information, on bone-fixed tattoos. Week 2: E11, a real-leg pilot with the D456 camera and pointer touches, the only step that leaves simulation. Week 3: CAMS-Knee (E9) if the data has arrived."

## Optional: calibrate a leg (2 minutes)

`make demo-wand` opens http://localhost:8765. Its second tab, "Method results", is the page used above, so the whole talk can run from this one address. Every run is calculated on this machine: start it before the talk, and wait for the first run (about 6 s). Fitted skin, other legs and motions than above: do not mix the numbers.

1. **The procedure.** Click: speed 2×, "Play everything" (about 35 s). Say: "A pointer touches four landmarks on each bone, all in the part a surgeon opens. In surgery the knee is open; here the pointer simply goes through the skin. The scan of the bone is laid onto these points, so we know the whole bone. Then the leg moves to the next hold, and we touch again. Orange is where the tattoos alone put the bone. The difference is the skin error at this pose."
2. **Tracking.** Click: step "Tracking". Say: "Between the holds the error is interpolated. From here on the pointer is gone, only the tattoos are seen. On 32 simulated legs, two extra holds bring flexion from 2.32 to 0.79 deg and varus from 3.19 to 1.16 deg."
3. **Any holds.** Click: example "Four holds: knee and hip". Say: "Thigh skin also moves with the hip. When the hip moves on its own, three holds that only bend the knee leave 4.00 deg of rotation error on the 32 legs. Four holds that also vary the hip leave 2.16."

The first leg, `skel_000`, has the largest flexion error of all 32 after the calibration (1.38 deg, median 0.67). For a typical leg choose `skel_021`, the closest to the median of all 32. Numbers: `wand_calibration/README.md`, "What it finds".

## If asked

- Is the leg realistic? Tab Bone under the skin: SKEL's bone came through the skin, so we move the skin, never the bone. The conclusions are the same before and after. It is a plausible test leg, not a validated one; there is no patella.
- Does the simulated skin move like real skin? Click "Fitted to measured legs", then tab Error and holds. Say: "We compared our skin with skin markers measured on a few real legs. It was off, so there is a second skin model fitted to them. On it, one hold still does the main work: flexion RMSE 3.06 deg with plain Kabsch, 0.82 deg with prior plus one hold. But the prior alone hardly helps any more: 2.86 deg. The factors come from a few people, two of them body donors, so this is a second opinion, not a validation."
- Tattoo placement: choose "Near knee", "Very high" or "Spread" at the top. All but Medium are outside the surgical sites, stress test only. Flexion RMSE of prior + 1 hold: near the knee 1.52 deg, medium 0.92, high 0.85, very high 1.31, spread 0.70. The conclusions also held on the first tattoo layout (page of the legs before the repair, README).
- What if a tattoo is lost for good? Click it on the leg. The page fits again without it, the holds included, and shows the new error in the table below the leg.
- Does the prior have to be trained for each placement? Tab Tattoo placement. At K = 0 yes: with the tattoos near the knee the prior of the medium placement gives 8.26 deg flexion, worse than plain Kabsch with 5.36; its own prior gives 3.72. At K = 1 the difference is at most 0.05 deg.
- Noise, missing tattoos and outliers: the levels are test settings, not measurements of our camera.
- Stand-in demo: a tiny pipeline check on simple bodies, not the result.
- Where do the holds come from on a real leg? Show "Calibrate a leg" (above). It needs a scan of the bones; without one the angles count from the first hold. The error of a real scan is not simulated. Not built yet: reading OptiTrack's own export, for which we have no sample file.
- Clinical use: none. Research prototype, synthetic data, oracle calibration.
