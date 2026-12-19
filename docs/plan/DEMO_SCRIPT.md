# Demo script (Christmas prototype, v0.2-xmas)

Length: 5 minutes. Follows `docs/plan/STORY.md`. Offline is fine.

Every number is synthetic: SKEL bodies, strict placement, consistency 0 (`skel_pop32_strict_c00`), 32 test bodies, 4-fold split by body. ASSUMED artefact amplitudes, TRACKING-ONLY. Numbers come from `PROGRESS.md` M14 step 5 and STORY.md, not from memory. **Headline: flexion.** The knee joint centre and the translations are a diagnostic display (WITHHOLD), never a result.

## Before

- `make demo-skel` (about 2 s) opens `outputs/viz/demo_skel.html`. No SKEL results on the machine: `make demo` (about 2.5 min, STAND-IN DEMO, its numbers differ and the summary says "Not shown").
- Viewer at Median body, K = 2, Oblique.

## Flow (one line per step: click, then say)

1. **Problem (0:00 to 0:40).** Click: viewer, Joint close-up, Error magnifier ×10, play. Say: "The tattoos sit on skin, and skin slides over bone. Plain Kabsch (orange) follows the skin, so the slide goes straight into the knee angles."
2. **Limit (0:40 to 1:20).** Click: Summary panel, "The limit". Say: "When all the skin on a bone slides together, the cluster stays rigid. No method that uses only the cluster's shape can see that shared slide. Holds measure the bone itself, but only at their angles."
3. **Holds (1:20 to 2:10).** Click: Error vs K, the flexion plot (REPORT badge); in the viewer, K = 1. Say: "One hold at 90 deg cuts flexion RMSE from 5.55 deg (plain Kabsch) to 1.25 deg with the prior plus one hold, 1.29 deg with holds only. Error by knee-angle band: what is left sits near the angle-space floor, a reference fitted with truth (CALIB_ORACLE). No flexion-based correction removes it."
4. **Prior and STA-off control (2:10 to 3:00).** Click: viewer K = 0, then the STA-off control panel. Say: "With no extra hold, the population prior removes most of the error. But with every skin-slide model switched off, Kabsch still has 4.4 deg and the prior 0.43 deg. So the K = 0 gain comes from SKEL's skin deformation, which all simulated bodies share. Whether real legs share it is untested."
5. **Viewer, six DOFs and badges (3:00 to 3:40).** Click: Worst body, Show toggles, Front and Side views, the ten error panels. Say: "All six DOFs, each with its badge: flexion REPORT, varus QUALIFY, internal rotation CHANGE ONLY, translations WITHHOLD. The joint centre panel is a diagnostic, not a result."
6. **Honest coverage (3:40 to 4:15).** Click: Coverage panel. Say: "The 95 % band holds the truth 93 to 97 % of the time, on target. The 68 % band is too wide, 80 to 85 % from one hold on, because the errors have heavy tails. The bands are not calibrated per family."
7. **January (4:15 to 5:00).** No click. Say: "Week 1: tibia placement fix (tuberosity rule) and the E12 placement stress test, then E10, does skin deformation carry bone information, on bone-fixed tattoos. Week 2: E11, a real-leg pilot with the D456 camera and pointer touches, the only step that leaves simulation. Week 3: CAMS-Knee (E9) if the data has arrived."

## If asked

- Old layout against strict panel: the conclusions hold on both tattoo layouts.
- Stand-in demo: a tiny pipeline check on simple bodies, not the result.
- Clinical use: none. Research prototype, synthetic data, oracle calibration.
