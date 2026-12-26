# Calibrate a leg with a wand, then track it

Touch a few landmarks on the opened knee with a pointer while the leg is held still. The scanned bones are laid onto these points, so each bone is known as a whole. Move the leg to the next hold and touch again. The holds show how far the skin has slid over the bone. After that the tattoos alone track the knee.

> **Every virtual leg here is synthetic**, with ASSUMED skin movement. Research prototype, not a medical device.

## Try it

```bash
make setup        # once
make demo-wand    # opens http://localhost:8765, stop with Ctrl-C
```

| Tab | Shows |
|---|---|
| Calibrate a leg | The whole procedure, from the first touch to tracking. Every run is calculated on this machine |
| Method results | The page of `make demo-skel` (or `make demo`), as it was last built |

"Play everything" shows the procedure from start to end; the buttons below the picture jump to a step. Change something on the left and press Calculate. New holds take about 8 seconds, other points or another wand less than one (measured on one Mac). Each run is added to the table at the bottom, and "Save this run as an offline page" writes one HTML file for a talk.

The same on the command line:

```bash
wand() { .venv/bin/python -m wand_calibration "$@"; }     # a short name for the commands below
wand run                                                 # all defaults
wand run hip_holds --set wand.miss_mm=0.5 --out my_run   # an example with one change; values per frame as CSV
wand sweep --vary points.femur --values 3 4 10 --set wand.miss_mm=1 --bodies skel_000 skel_001 --repeats 3
wand page my_procedure.json --out my_run.html --open     # the run as one offline page
wand export --out my_leg                                 # the measurements as files, the form a real leg would have
```

## What can be set

One JSON file, the same for the page and the command line. Everything has a default, so `{}` is a complete procedure. Examples are in [setups/](setups/).

```json
{
  "source": {"body": "skel_004", "skin": "fitted", "tattoos": "high"},
  "holds": [{}, {"knee": 30}, {"knee": 90, "hip": 20, "varus": 3, "anterior_mm": 2}],
  "points": {"femur": 6, "tibia": ["tibial tubercle", "medial plateau", {"name": "mine", "at_mm": [30, 5, -40]}, 5]},
  "wand": {"tilt_deg": 30, "miss_mm": 0.5, "per_point": {"femur/lateral epicondyle": {"tilt_deg": 60, "turn_deg": 90}}},
  "tracking": {"motion": "knee_hip"}
}
```

| Setting | What it takes | Default |
|---|---|---|
| `holds` | Any number of poses, any order; the first is the reference hold. Each has `knee`, `varus`, `rotation`, `hip`, `hip_side`, `hip_rotation` (deg), `lateral_mm`, `anterior_mm`, `distraction_mm` | knee 0, 30, 90; the hip bends half as far as the knee |
| `points` | Per bone how many (3 to 40), or a list of landmarks (below), own places and a number of further points spread over the open bone | 4 landmarks per bone |
| `wand.tilt_deg`, `turn_deg` | Angle to the bone surface and the direction it tilts to (0 = up the leg), for all points or in `per_point` | straight in, tilted only as far as needed to stay clear of bone |
| `wand.hand_deg` | How much the angle varies from touch to touch (sd) | 8 |
| `wand.miss_mm`, `tip_mm` | Errors: the tip rests beside the landmark (sd per direction along the bone), the tip length is wrong | 0, an exact wand |
| `source` | A simulated leg (`body`, `skin`, `tattoos`, `camera_noise`) or `"kind": "files"` (below) | skel_000, fitted skin, medium tattoos |
| `tracking` | `motion`: random, exam, knee_bend, screw_home, screw_home_supine, knee_hip; or `poses`, a list of your own | random |
| `correction` | `angles` the skin error depends on, `method` between the holds | auto (below) |
| `frames` | `scan`: the bones are known from a scan; `landmarks`: no scan, the touches of the first hold stand for the bones | scan |
| `checks` | When a measurement is refused (`fit_mm`, `turn_deg`) or warned about (`still_mm`) | 8 mm, 35 deg, 3 mm |

An exact wand gives the same result at any angle; the angle then changes only the picture. It matters as soon as `tip_mm` is not 0. OptiTrack itself is not simulated: its accuracy is taken as more than enough, so the tip is simply known.

A run with `miss_mm` is one random draw of the hand. To compare settings, use `sweep` with several bodies and `--repeats`. All 32 bodies (`--bodies all`) take two to five minutes; three are calculated at a time, because each needs about 3 GB of memory.

A pose outside the range the simulated leg was tested in runs with a warning. A pose at which the bone would leave the skin is refused.

## How the points place the bone

The question at every hold is: where is the whole bone, when only a few points on its knee end can be touched?

1. **Before:** the bones are known from a scan (CT). On it the landmarks are marked, and its axes are set: hip centre, ankle and knee centre are all in the scan.
2. **Pairs:** at a hold, the scanned bone is moved so that its marks come as close as possible to the touched points of the same name (least squares, Kabsch).
3. **Surface:** a hand that misses a landmark slides along the bone, but the tip still rests on it. So the bone is moved further until the touched points lie on its surface. A miss along the surface counts only a fifth of one off the surface.
4. The whole bone is now placed, with its long axis, although nothing outside the knee was touched.

This is how image-based knee robots register a bone. Every hold is done by itself, so a hold may use other points than the one before. Each bone needs three points that are not on one line.

It is better than matching each hold to the touches of the first one, because the scan has no slips in it and the surface averages out the others. Flexion error on all 32 bodies with a hand that slips by 1 mm (sd per direction): 1.04 against 1.49 deg with 4 points per bone, 0.79 against 0.92 deg with 25.

**Without a scan** (`"frames": "landmarks"`) the touches of the reference hold take its place. The bones then get axes from the epicondyles, the trochlear groove and the anterior cortex, so touch these four on the femur. The long axes stay unknown: all angles count from the reference hold, and hip and ankle never come in. Robots without a scan get the long axes by circling the leg about the hip and by touching the ankles through the skin; that is not built here.

## The landmarks

All of them lie in the opened knee (femur up to 75 mm above the joint, tibia to 85 mm below it). Places beyond that are refused, also when they are picked on the bone. The default is four per bone, spread around the knee and open at every knee angle: both epicondyles, trochlear groove and anterior cortex; tibial tubercle, Gerdy's tubercle, medial plateau edge and medial metaphysis.

| Femur | Used in surgery for | Open |
|---|---|---|
| medial epicondyle | Inner end of the epicondylar axis [1, 2]; MAKO puts its femoral control mark near it [3] | always |
| lateral epicondyle | Outer end of the epicondylar axis [1, 2] | always |
| trochlear groove | Front end of Whiteside's line, for the turn of the implant [1, 4] | always |
| anterior cortex | Size of the implant and notching [1] | always |
| femoral knee centre | Top of the notch; the long axis starts here [1] | bent knee |
| medial, lateral distal condyle | How much bone is cut [1] | bent knee |

| Tibia | Used in surgery for | Open |
|---|---|---|
| tibial tubercle | Its inner border is the front end of the Akagi line, for the turn of the implant [1, 5]; MAKO puts its tibial control mark beside it [3] | always |
| Gerdy's tubercle | Proposed guide for the tibial cut [6] | always |
| medial, lateral plateau edge | The line between the two borders is one guide for the turn of the implant [8] | always |
| medial metaphysis | Pins of robots, 2 to 3 cm below the joint [1] | always |
| tibial knee centre | Behind the anterior cruciate ligament; the long axis starts here [1] | bent knee |
| medial plateau | How much bone is cut [1] | bent knee |

- **Left out:** the back of the condyles, the lateral joint surface and the foot of the posterior cruciate ligament. Surgeons use them, but a straight probe does not reach them from the front while femur and tibia touch (tried on seven bodies at five knee angles).
- **Never needed:** hip centre and ankles. They are not in the wound.
- **Bent knee:** joint surfaces count as open from 45 deg of knee bend. That number is our assumption. At a hold where a point is not open it is left out.
- **How well surgeons hit them:** the epicondyles are among the hardest to find. In one study the marks of several surgeons spread over about 280 mm² on each side [7]. So a hand that misses by 1 to 3 mm is realistic, and more points help (below).
- Where each landmark lies on a mesh is a rule in `landmarks.py`, checked on SKEL bodies in `tests/test_landmarks.py`. SKEL's bones are smooth: small bumps such as Gerdy's tubercle are a place there, not a shape.

Sources: [1] image-free guide for the VELYS robot, doi 10.1002/jeo2.70902. [2] Definitions of the epicondylar axis, PMC9878997. [3] MAKO: 40 points per bone in ten groups of four, Dretakis 2024, [Medicina 60(2):262](https://www.mdpi.com/1648-9144/60/2/262); [the operation step by step](https://www.jomi.com/article/214/mako-robotic-arm-assisted-total-knee-arthroplasty/procedure-outline). [4] Whiteside's line varies more than the epicondylar axis, [Yan 2008](https://doaj.org/article/15a6aeea6adb4d049bd1ffe85986e33e). [5] Akagi line, Saffarini 2019, doi 10.1007/s00167-018-5131-z. [6] doi 10.52312/jdrs.2024.1531. [7] doi 10.1016/j.arth.2005.10.020. [8] Siston 2006, doi 10.1097/01.blo.0000229335.36900.a0.

## The wand

The page draws the [OptiTrack digitizing probe](https://www.optitrack.com/accessories/digitizing-probe) (Micron Series, MSP0001) to scale: one piece of black aluminium, four markers on a flat Y-shaped frame, and a carbide needle.

| Size | Value | From |
|---|---|---|
| Length, tip to end | 270 mm | [a paper that uses it](https://arxiv.org/html/2508.18481v1) |
| Markers | 4 balls of 12.7 mm (half an inch) | common size; it fits the length |
| Everything else | see `page/probe.js` | one model fitted to four OptiTrack pictures, within 1 pixel (rms) in each |

- OptiTrack publishes no drawing, so sizes other than the length may be off by a millimetre or so. The markers do not enter any calculation; only the tip does.
- The simulated wand has the same shape where it matters: a needle and a rod of 6 mm, 27 cm long. It never passes through bone and never comes from behind. If no such path to a point exists, the point is left out at that hold.
- OptiTrack itself is not simulated. A resting tip varies by about 0.2 mm in [one test](https://link.springer.com/article/10.1007/s10439-025-03753-8), far less than a hand misses a landmark.

## Where the points can come from

The calibration knows only labelled points: which bone, which point, at which hold, where, and from which source. It does not matter what measured them, and one leg can mix several systems: `touches` takes one table or a list of them.

```json
{
  "source": {
    "kind": "files", "side": "right",
    "touches": [{"file": "optitrack.csv", "units": "mm", "columns": {"x": "Tip X", "y": "Tip Y", "z": "Tip Z"}},
                {"file": "camera_points.csv", "transform": [[1, 0, 0, 0.2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}],
    "tattoos": {"file": "tattoos.csv"},
    "scan": {"file": "scan.csv"},
    "scan_surface": [{"bone": "femur", "file": "femur.stl"}, {"bone": "tibia", "file": "tibia.stl"}]
  }
}
```

| Table | Columns | |
|---|---|---|
| `touches` | hold, bone, point, x, y, z | the points touched on the bones |
| `tattoos` | hold, frame, id, bone, x, y, z | `hold` empty: a frame to track. Several frames in one hold are averaged |
| `scan` | bone, point, x, y, z | the same points as marked on the scanned bone |
| `bone_poses` | hold, bone, pose | instead of touches: a measured 4x4 pose, 16 numbers row by row |
| `hold_times` | hold, from, to | optional: then a `time` column in the other tables says which hold it is |
| `truth` | hold or frame, bone, pose | optional, only for the error. A real leg has none |

- Files are CSV, TSV, JSON or NPZ. `"rows": [...]` instead of `"file"` takes the table directly, also as a pandas table from Python.
- `columns` maps our names to the names in the file, `units` is m, cm or mm, `transform` brings a second coordinate system into the common one (metres).
- [setups/from_files.json](setups/from_files.json) is a working example. Its leg is made up, written by `export`.

- `scan_surface` is the surface of each scanned bone as binary STL, in mm unless `units` says otherwise. It is optional; without it only the pairs are used. Scan table and surface share one frame per bone: X to the subject's right, Y to the front, Z up the bone, origin at the knee centre.
- Files written by `export` from a SKEL body contain the shape of its bones. SKEL is licensed: do not pass them on. The example in `setups/` is a stand-in body without a licence.

## How it works

```
sources/       labelled points, tattoos, scan     simulator.py, files.py -> recording.py
frames.py      the bones at every hold: the scan laid onto the touches
run.py         at every hold: where the tattoos put the bone, and how far off that is (the skin error, a twist per bone)
correction.py  the skin error between the holds
run.py         tracking: tattoo fit (Kabsch), then the correction at the angles that fit shows
```

- Bone axes: X to the right, Y to the front, Z up the bone, origin at the knee centre. They are the axes of the scan, which are the simulator's own here, so angles are the same as in the tab "Method results".
- The estimator is that of `calibrated_kabsch` (`estimate_frame`, `Calibration`). With bone poses that are exactly right the results are those of its method "holds only", on all 32 bodies (`tests/test_run.py`).

### Correction

`auto` makes the skin error depend on the knee angle, and on the hip too when the holds move it on its own.

- **through holds** follows straight lines between the holds, for any number of holds and any angles (`"angles": ["knee", "varus"]`). With the knee alone it is the piecewise linear correction of `calibrated_kabsch`.
- **surface** is the knee and hip surface of `calibrated_kabsch`, for two to five holds that differ enough. `auto` takes it where it fits.

Four holds that vary knee and hip (`hip_holds`), the motion `knee_hip`, all 32 bodies, root mean square error in deg, flexion / varus / internal rotation:

| The correction depends on | Fitted skin | Original skin |
|---|---|---|
| nothing, tattoos alone | 3.03 / 4.57 / 6.37 | 4.43 / 8.22 / 7.08 |
| knee | 1.15 / 1.69 / 2.94 | 0.95 / 3.02 / 3.29 |
| knee and hip, through holds | 0.84 / 1.10 / 2.16 | 0.79 / 1.65 / 2.17 |
| knee and hip, surface | 0.83 / 1.10 / 2.16 | 0.75 / 1.60 / 2.13 |

```bash
wand sweep hip_holds --vary correction --bodies all \
  --values '{"angles":"knee"}' '{"angles":["knee","hip"],"method":"through holds"}' '{"method":"surface"}'
# the last column: the same with --set source.skin=original
```

## What it finds

All 32 simulated bodies, fitted skin, medium tattoos, exact wand unless it says otherwise. Root mean square error in deg over the bodies. Synthetic, skin movement ASSUMED.

**How many holds.** Random motion, in which the hip also moves on its own by up to 30 deg.

| Holds (knee angle) | Flexion | Varus | Internal rotation |
|---|---|---|---|
| tattoos alone | 2.32 | 3.19 | 4.51 |
| 0 | 2.31 | 3.21 | 4.48 |
| 0, 90 | 1.00 | 1.28 | 2.88 |
| 0, 30, 90 (default) | 0.79 | 1.16 | 2.37 |
| 0, 30, 60, 90, 110 | 0.79 | 1.16 | 2.37 |

The first extra hold does most of the work, a second one a little, and more holds that only bend the knee do nothing. Legs differ: with the default holds the flexion error lies between 0.37 and 1.38 deg, median 0.67. The first leg of the list, `skel_000`, is the one with 1.38; `skel_021` is the closest to the median in all angles.

```bash
wand sweep --vary holds --values '[0]' '[0,90]' '[0,30,90]' '[0,30,60,90,110]' --bodies all
```

**When the hip moves on its own.** Motion `knee_hip`, a slow path in which knee and hip bend separately.

| Holds (knee/hip) | Flexion | Varus | Internal rotation |
|---|---|---|---|
| tattoos alone | 3.03 | 4.57 | 6.37 |
| 0/0, 30/15, 90/45 (default) | 1.21 | 1.66 | 4.00 |
| 0/0, 90/0, 0/90, 90/90 (`hip_holds`) | 0.83 | 1.10 | 2.16 |
| the same four and 45/45 | 0.58 | 0.79 | 1.44 |

Holds that vary the hip correct what the hip does to the skin of the thigh. The hold in the middle helps because the motion passes close to it. Knee 90 with the hip at 0 means that the lower leg hangs over the edge of the table.

```bash
wand sweep --set tracking.motion=knee_hip --vary holds --bodies all --values '[0,30,90]' \
  '[{"hip":0},{"knee":90,"hip":0},{"knee":0,"hip":90},{"knee":90,"hip":90}]' \
  '[{"hip":0},{"knee":90,"hip":0},{"knee":0,"hip":90},{"knee":90,"hip":90},{"knee":45,"hip":45}]'
```

**When the hand misses the landmark.** The tip then rests beside it on the bone. Three default holds, random motion, 4 landmarks per bone, three random draws per body.

| Tip rests beside it by (sd per direction) | Flexion | Varus | Internal rotation |
|---|---|---|---|
| 0 | 0.79 | 1.16 | 2.37 |
| 0.3 mm | 0.82 | 1.20 | 2.38 |
| 0.5 mm | 0.87 | 1.26 | 2.41 |
| 1 mm | 1.04 | 1.53 | 2.52 |
| 2 mm | 1.55 | 2.32 | 2.95 |

**More points against a missing hand.** The same with 1 mm.

| Points per bone | Flexion | Varus | Internal rotation |
|---|---|---|---|
| 3 | 2.14 | 1.61 | 2.64 |
| 4 (default) | 1.04 | 1.53 | 2.52 |
| all 7 landmarks | 0.94 | 1.34 | 2.51 |
| 10 | 0.83 | 1.17 | 2.38 |
| 25 | 0.79 | 1.16 | 2.37 |
| 40 | 0.79 | 1.16 | 2.37 |

A miss of 0.5 mm costs little, 1 mm a third more flexion error, 2 mm twice as much. Ten points per bone bring nearly all of it back, 25 all of it: the many slips average out on the bone's surface. Three points are enough only for an exact wand. The seven landmarks help less than ten points, since three of them on the femur and two on the tibia are open only at the 90 deg hold.

**With and without a scan.** The same with 1 mm and 4 landmarks.

| The bones are known from | Flexion | Varus | Internal rotation |
|---|---|---|---|
| a scan | 1.04 | 1.53 | 2.52 |
| the touches of the first hold | 1.49 | 1.74 | 2.62 |
| a scan, 25 points per bone | 0.79 | 1.16 | 2.37 |
| the touches of the first hold, 25 points | 0.92 | 1.32 | 2.43 |

```bash
wand sweep --vary wand.miss_mm --values 0 0.3 0.5 1 2 --repeats 3 --bodies all
wand sweep --set wand.miss_mm=1 --vary points --repeats 3 --bodies all \
  --values '{"femur":3,"tibia":3}' '{"femur":4,"tibia":4}' '{"femur":10,"tibia":10}' '{"femur":25,"tibia":25}' '{"femur":40,"tibia":40}'
# all 7 landmarks: lists of their names, as in setups/joint_points.json
wand sweep --set wand.miss_mm=1 --vary frames --values '"scan"' '"landmarks"' --repeats 3 --bodies all
wand sweep many_points --vary frames --values '"scan"' '"landmarks"' --repeats 3 --bodies all
```

## A real leg

The code after `sources/` does not change. What a session has to deliver:

1. The tattoos with ids, at the holds and afterwards.
2. The wand tip for every touch, labelled with bone, point and hold.
3. A scan of both bones with the landmarks marked and the axes set, or `"frames": "landmarks"`.
4. The transform between the two systems, if the tattoos and the wand are measured by different ones.

Open points:

- **The scan counts as exact.** Here it is the mesh of the simulated bone itself. A real one adds the error of cutting the bones out of the CT, and cartilage: CT does not show it, but the tip rests on it. A setting for that is not built.
- **Without a scan** the angles count from the first hold. The long axes would need the hip centre from circling the leg and the ankles through the skin; not built.
- OptiTrack's own export was not tested, because we have no sample file. A plain table works.
- The learned prior of `calibrated_kabsch` is not used here. It was trained in the simulator's bone frames, and it adds little once there is an extra hold: flexion 0.88 to 0.82 deg on the fitted skin (`docs/SKIN_MODELS.md`).

## Change it

| To add | Do this |
|---|---|
| a source of points | one file in `wand_calibration/sources/` with `record(procedure) -> Recording`, one line in `SOURCES` |
| a landmark | one `Landmark` in `LANDMARKS` (`landmarks.py`): name, use, and the rule that finds it on a mesh; the page lists it |
| an example | one JSON in `setups/` with a `name` and a `note`; the page lists it |
| a step in the demo | one `step` and its `clip` in `page/story.js`, its values in `PANELS` (`page/calibrate.js`) |

Nothing in `calibrated_kabsch` or `knee_viz` imports this package. The page takes its 3D view, charts and styles from `viz/knee_viz/static/`. `tests/test_architecture.py` checks what each module may use: settings, frames, correction and file reading work without the simulator.

```bash
.venv/bin/python -m pytest -q wand_calibration/tests                  # everything, needs Chrome for the page
.venv/bin/python -m pytest -q -m "not slow" wand_calibration/tests    # without the browser and the 32-body check
```
