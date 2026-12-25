# Prototype master plan: learned post-Kabsch correction for skin-tattoo knee tracking

Date: Wed 16 Dec 2026. Owner: Jan Winterer. Base: `JanWinterer/Knee-Tattoos`, branch `skel-6dof`, commit `a32a3b8`.
Target: a working prototype testbed by Wed 23 Dec 2026, physical tests in January, paper and final presentation by end of January 2027.

Status of this document: research plan. Nothing in the repository was changed. All code below is illustrative pseudocode.

How this plan was made: the PI read the code (snapshot verified by hash). Two agents were started, one for a code audit and one for this plan. Both stopped at the account usage limit before writing results. The PI then wrote both parts. The audit sits in `notes/CODE_AUDIT.md`.

---

## 1. The idea in one page

The current estimator works like this. Per segment, Kabsch fits the tattoo cluster motion `M` since calibration. The bone is assumed to move the same way: `B = M @ B0`. The knee pose is `T_FT = inv(B_femur) @ B_tibia`.

The error comes from skin sliding over bone. Most of the slide is a rigid shift of the whole tattoo cluster, which no residual reveals. So the Kabsch bone pose is off by a 6-DOF transform, the same for all tattoos on the segment, and the size of the offset depends on the joint angles.

The new stage adds a learned correction after Kabsch:

```
K      = M @ B0_ref                       Kabsch bone pose (existing)
x      = features(first-pass knee pose, femur orientation change, body features)
C(x)   = exp( f(x) ),  f(x) in R^6        predicted correction, with covariance
B_hat  = K @ C(x)                         corrected bone pose
repeat once with angles from B_hat
```

Training target per frame and segment, from the simulator:

```
y = log( inv(K) @ B_true )                six numbers: 3 rotation, 3 translation
```

Learning has two levels:

1. Population prior. Fit the correction curve on many simulated bodies. Store the average curve and how much curves vary between bodies.
2. Patient fine-tuning. Take a few calibration holds where the true bone pose is known (simulator now, pointer touches on divots in January, X-ray with beads later). Update the curve for this patient with a Bayesian posterior. Keep one hold back as a check.

Why this design, in plain terms:

- The correction plugs into an existing hook. The code already supports a calibration whose bone frame depends on the knee pose (`depends_on_pose`, `second_pass`). A correction `B0(x) = B0_ref @ C(x)` is exactly such a calibration.
- The simulator's skin is not human skin. SKEL glues skin to bone through blend weights and the STA field follows rules the team wrote. A prior trained on SKEL gives the shape of the curve, never the patient's values. Patient holds are mandatory.
- The council found the existing synthetic test circular: the STA field is linear in the same angles as the interp mode. So the testbed needs new artefact families and splits holding whole families out.

What the prototype must answer by Christmas, on synthetic data only:

1. Does a population prior plus K holds beat K holds alone, and for which K?
2. Does the prior hurt when the test artefacts come from a family absent in training?
3. Are the uncertainty bands honest (coverage near nominal on held-out bodies)?

---

## 2. Definition of done

### Christmas prototype (Wed 23 Dec)

1. `make demo` runs on a fresh clone without SKEL files, in under 10 minutes on the MacBook Air, and opens a comparison dashboard offline.
2. The demo generates a population on the stand-in body, trains the prior, fine-tunes on held-out bodies, and compares at least 5 methods: single-pose Kabsch, multi-pose interp, robust Kabsch, correction with prior plus holds, correction with holds only.
3. Splits hold out whole bodies and at least one whole artefact family.
4. Every method reports per-DOF errors under the council policy (flexion REPORT, varus-valgus QUALIFY, IE change only, translations WITHHOLD) and, where available, uncertainty with coverage.
5. `make demo-skel` runs the same pipeline on SKEL bodies on the Mac (licensed files present).
6. All visualization code lives in `viz/`. An architecture test proves `calibrated_kabsch` never imports `knee_viz`.
7. CI runs lint and the fast tests on every push. All existing tests still pass.
8. Every synthetic number carries its label.

### January version (end of January)

1. Calibration from pointer touches (`frame_source='landmarks'`) with a touch-noise model.
2. A D456 recording adapter from `marker_tracking` output to trials, with calibration holds.
3. Physical-model results: week-1 tests from the council blueprint (divot repeatability first).
4. At least two alternative ideas in the same bench: hip-centre factor, bone-fixed printed targets.
5. A frozen results set and the figure pipeline for the paper.

---

## 3. Target repository structure

Evolution, not rewrite. `marker_tracking/` stays as is.

```
Knee-Tattoos/
  CLAUDE.md                         project rules for Claude Code (under 200 lines)
  Makefile                          setup, check, test, demo, demo-skel, viz
  pyproject.toml                    root: ruff and pytest config only
  .github/workflows/ci.yml          lint and fast tests on push
  .claude/                          settings.json, hooks/, agents/
  docs/
    plan/                           MASTER_PLAN.md, MILESTONES.md, PROGRESS.md, DEMO_SCRIPT.md
    SKEL_6DOF.md, MULTI_POSE_CALIBRATION.md, ROBUST_FIT.md
  configs/
    sta_default.json                existing
    artefacts/*.json                one file per artefact family setting
    datasets/*.json                 population, motions, families, seeds
    experiments/*.json              methods x datasets x splits x holds
  calibrated_kabsch/
    calibrated_kabsch/
      core/                         estimator, imports only core
        correction/                 NEW: se3.py, basis.py, model.py, posterior.py, calibration.py
      data/                         Trial, io, NEW dataset.py (shards, manifest), holds.py
      sim/                          generator, NEW population.py, artefacts/ (registry)
      learning/                     NEW: targets.py, features.py, fit_population.py
      evaluation/                   metrics, NEW diagnostics.py, uncertainty.py, policy.py
      experiments/                  NEW: methods.py, config.py, splits.py, runner.py, results.py
      pipeline.py                   one run (unchanged role)
      cli.py                        data commands only, no figures
    tests/                          mirrors the package
    scripts/                        thin wrappers over package functions
  viz/                              NEW: the only place for figures, viewers, Blender scenes
    pyproject.toml                  package knee_viz, depends on calibrated_kabsch
    knee_viz/
      style.py
      plots/                        run figures, comparison figures, correction curves
      viewers/                      demo, skel, robust, multi_pose, correction (HTML payload builders)
      templates/                    HTML templates
      static/vendor/                three.js, d3 (offline)
      dashboard.py                  experiment comparison page
      cli.py                        python -m knee_viz report|compare|viewer|dashboard
    blender/                        blender_import_knee.py (moved)
    tests/
  marker_tracking/                  unchanged
  scripts/                          SKEL export scripts (torch, licensed models)
  run_knee_bend.py                  unchanged entry point
```

### Layer rules (extended architecture test)

| Layer | Allowed imports |
|---|---|
| core | core |
| data | core, data, paths |
| sim | core, data, sim, paths |
| learning | core, data, learning |
| evaluation | core, data, evaluation |
| experiments | core, data, sim, learning, evaluation, pipeline, experiments, paths |
| pipeline | core, data, evaluation, paths |
| cli | everything inside calibrated_kabsch |
| knee_viz (separate package) | calibrated_kabsch.core, .data, .evaluation, .paths, and saved files |
| calibrated_kabsch, any layer | never knee_viz |

`learning/` sees truth, because training needs targets. `core/correction/` never sees truth. Fine-tuning from holds counts as calibration: a hold carries a measured bone pose, the same way the multi-pose calibration takes bone frames as arrays today.

---

## 4. Interfaces (pseudocode)

### 4.1 Estimation context and the extended hook

```python
@dataclass(frozen=True)
class EstimationContext:            # core/estimate.py
    knee_pose: np.ndarray           # (4,4) current T_FT estimate
    femur_rotation_change: np.ndarray  # (3,) rotvec of femur cluster since calibration, hip proxy
    body: np.ndarray | None         # pre-op features, e.g. thigh length, girth (metres)

class Calibration:                  # base.py, extended
    depends_on_pose: bool
    def reference(self, seg, knee_pose=None, context=None) -> tuple[P0, B0]
    def reference_cov(self, seg, context) -> np.ndarray | None   # (6,6) or None

EstimatorConfig.n_passes: int = 2   # 2 reproduces today's second pass
PoseResult.cov_correction: dict[seg, (6,6)]
PoseResult.dof_std: dict[str, float]   # from sampling the correction
```

Default behaviour stays bit-identical. A regression test runs today's oracle and multi-pose runs and compares `estimates.csv` exactly.

Observable features only. In surgery nobody measures hip angles. The hip proxy is the femur cluster rotation since calibration in camera coordinates, valid while the pelvis stays still on the table. An `oracle_features` method uses the simulator's true hip angles, labelled ORACLE-FEATURES, as an upper bound.

### 4.2 Correction model

```python
@dataclass
class BasisSpec:                    # core/correction/basis.py
    flexion_knots_deg: tuple        # cubic B-spline, e.g. (0, 30, 60, 90, 120)
    hip_terms: bool                 # adds linear terms in the 3 hip-proxy components
    def __call__(self, features) -> np.ndarray   # (p,)

@dataclass
class CorrectionModel:              # core/correction/model.py
    basis: BasisSpec
    mean: dict[str, np.ndarray]     # seg -> (6p,) population mean of coefficients
    cov: dict[str, np.ndarray]      # seg -> (6p,6p) between-body covariance
    noise: dict[str, np.ndarray]    # seg -> (6,6) within-body residual covariance
    label: str                      # e.g. "prior: stand-in, families A+B"
    def predict(self, seg, features) -> tuple[np.ndarray, np.ndarray]  # mean (6,), cov (6,6)
    def save(path) / load(path)     # JSON metadata + npz arrays
```

Per-body model: `y_t = W_b phi(x_t) + e_t`, with `vec(W_b) ~ N(mean, cov)` and `e_t ~ N(0, noise)`.

### 4.3 Population fit (learning/fit_population.py)

1. Per training body: ridge least squares for `W_b`.
2. `mean` = average of `vec(W_b)`.
3. `cov` = shrunk covariance of `vec(W_b)` (Ledoit-Wolf), because bodies are few compared with coefficients.
4. `noise` = covariance of residuals.

A test recovers known `mean` and `cov` from synthetic linear-Gaussian data.

### 4.4 Fine-tuning (core/correction/posterior.py)

```python
@dataclass
class Hold:                         # data/holds.py
    frames: list[int]               # still frames of the hold
    bone_frames: dict[str, np.ndarray]   # measured B_k per segment
    source: str                     # 'simulator' | 'touch' | 'xray'
    meas_cov: dict[str, np.ndarray] # (6,6) per segment, from touch noise or 0

def fine_tune(model, holds_features, holds_targets, meas_cov) -> CorrectionModel
    # Gaussian posterior of vec(W) given K holds:
    # precision = inv(cov) + sum_k Phi_k^T inv(noise + meas_cov_k) Phi_k
    # mean_post = inv(precision) (inv(cov) mean + sum_k Phi_k^T inv(...) y_k)
```

With zero holds the posterior equals the prior. With a flat prior (`cov` large) the result equals holds-only regression, which is the "patient only" method.

### 4.5 Correction calibration (core/correction/calibration.py)

```python
class CorrectionCalibration(Calibration):
    base: Calibration  # P0, B0_ref from the reference hold
    model: CorrectionModel  # posterior after fine-tuning
    depends_on_pose = True

    def reference(self, seg, knee_pose=None, context=None):
        mu, _ = self.model.predict(seg, features(context))
        return self.base.P0[seg], self.base.B0[seg] @ se3_exp(mu)
```

### 4.6 Methods and experiments

```python
class Method(Protocol):             # experiments/methods.py
    name: str
    needs_training: bool
    def fit(self, train: DatasetView) -> None            # no-op for classic methods
    def calibrate(self, trial, holds: list[Hold]) -> Calibration
    estimator: EstimatorConfig

METHODS = {
  'kabsch_single':        ...,      # oracle reference hold, today's default
  'multi_pose_interp':    ...,      # existing interp mode over the holds
  'robust_kabsch':        ...,      # PRESETS['full_huber']
  'correction_prior':     ...,      # population prior, reference hold only
  'correction_finetuned': ...,      # prior + K holds
  'correction_holds_only':...,      # flat prior + K holds
  'correction_oracle_features': ...,# upper bound, labelled
}
```

Experiment config (JSON):

```json
{
  "name": "xmas_main",
  "dataset": "configs/datasets/standin_pop64.json",
  "methods": ["kabsch_single", "multi_pose_interp", "robust_kabsch",
              "correction_prior", "correction_finetuned", "correction_holds_only"],
  "splits": [{"kind": "leave_bodies_out", "test_fraction": 0.25, "seed": 0},
             {"kind": "leave_family_out", "family": "hysteresis"}],
  "n_holds": [1, 2, 3, 4, 6],
  "hold_flexions_deg": [0, 30, 60, 90, 110, 15],
  "seeds": [0, 1, 2]
}
```

---

### 4.7 Frame flags (reference)

From the council blueprint (`06_IMPLEMENTATION_BLUEPRINT.md`, not in the repo), given by the user on 2026-12-18. A frame can carry several flags. M8c implements only `OUT_OF_FLEX_BAND`; the others come in later milestones.

| Flag | Meaning |
|---|---|
| `OUT_OF_FLEX_BAND` | flexion outside the calibrated band |
| `OUT_OF_HIP_BAND` | hip angle outside the calibrated band |
| `SUBSET_CHANGE` | visible tattoos differ from the calibration subset beyond a set share |
| `DEFORM_OOD` | patch deformation far from the stored descriptor at this flexion |
| `HIGH_RESIDUAL` | fit residual above the noise gate |
| `STAGE_DRIFT` | fiducial re-check differs beyond the calibration error |
| `CALIB_ORACLE` | calibration from truth, simulation only |

`OUT_OF_FLEX_BAND`, exact rule (user, 2026-12-18). The band is the flexion range the correction was fitted on, per method:
- prior only: the training data's flexion range;
- holds only: the range of that body's holds used;
- prior plus holds: the union of both.

A frame is flagged when its first-pass flexion lies outside the band, with no margin. The correction there holds the edge value. The flag is written per frame into the results. The M8c step 6 table counts the flagged frames and reports the errors twice, with flagged frames included and excluded.

## 5. Data formats

### 5.1 Dataset shard

One `.npz` per (body, motion, artefact family, seed):

| Key | Shape | Content |
|---|---|---|
| `markers` | (F, N, 3) float64 | tattoo centres, metres, NaN when unseen |
| `marker_ids`, `marker_segment`, `marker_admissible` | (N,) | ids, FEMUR/TIBIA/IGNORE, incision flag |
| `B_F`, `B_T` | (F, 4, 4) | true bone frames, marker coordinates |
| `T_FT` | (F, 4, 4) | true knee pose |
| `motion_table`, `motion_columns` | (F, C), (C,) | the motion table the trial was made with |
| `hold_frames` | ragged, JSON | frames of each calibration hold (`Trial.calib_poses`) |
| `body` | JSON | body id, generator (`standin` or `skel`), gender, betas (SKEL), shape (stand-in), anthropometrics, seed |
| `artefacts` | JSON | list of (family name, parameters, seed, ASSUMED label); a mix has several |
| `meta` | JSON | motion, seed, label, generator version, config hash, git commit |

Full meshes stay out of shards. A viewer regenerates them on demand from the body record.

As built in M4: `calibrated_kabsch/calibrated_kabsch/data/dataset.py`, whose docstring lists every key. The table above is updated to it. Float64, not float32, so Trial to shard to Trial is exact. The shard also keeps `frames`, `times_s`, the calibration snapshot and the true tattoo centres of the Trial.

### 5.2 Manifest

`dataset.json`: name, generator version, config, config hash. `manifest.csv`: one row per shard with body id, motion, family, seed, split tags, file name, frame count. As built in M7: no creation time in either file, so generating a dataset twice gives the same bytes; the time and the wall time go into `generate.json`, the generator's log. Split tags: `body:train` or `body:test`, and `family:<name>` per family of the shard's mix.

### 5.3 Run directory

```
output/experiments/<experiment>/<config_hash>/
  config.json                      the resolved config
  models/<split>/<method>.json|npz trained priors
  runs/<split>/<method>/<shard>/   estimates.csv, run.json, diagnostics.npz
  results.csv                      long format, one row per method x shard x DOF x n_holds
  summary.csv                      aggregated table
```

### 5.4 Results columns

`experiment, config_hash, split, method, n_holds, body_id, family, seed, dof, rmse, mae, bias, p95_abs, max_abs, change_rmse_matched_flex, coverage_68, coverage_95, frac_ok, policy, label`

### 5.5 Bodies, holds and seeds (user decisions, 2026-12-17)

- Holds: one holds shard per body, motion name `calibration_holds`, linked to that body's motion shards by `body_id`. Every shard of a body carries the same body record (`check_manifest` checks this from M5 on). M7 settles the generation, and M11 `holds_from_shard` reads the holds shard.
- Tissue seed rule: the artefact coefficients, the skin sliding behaviour of a body, are drawn from the body's seed, so the holds and the motions of one body share the same tissue. Per-shard seeds draw only recording noise (camera noise, dropout). The body seed feeds independent streams (`sim/population.body_rng`): `shape` for the betas or stand-in shape, `tissue` for the artefact coefficients.
- Anthropometrics, measured at pose 0, in metres, for stand-in and SKEL bodies: `height_m`, `thigh_length_m` (hip centre to knee centre), `shank_length_m` (knee centre to ankle centre), `thigh_girth_m` (mid-thigh), `calf_girth_m` (largest), `knee_width_m`, `tissue_thickness_thigh_m` and `tissue_thickness_shank_m` (mean distance from the tattoo patch region to the bone surface). A measure that cannot be taken is absent, never 0.
- SKEL betas: standard normal, clipped at +-2.5, both genders, seeded per body.
- Main dataset (M8c, 2026-12-18): SKEL bodies (`skel_pop32` and its consistency variants) for every result, preview and `make demo-skel`. Stand-in bodies only for tests, CI and quick checks, labelled as the CI and no-licence fallback.
- Holds (M8c): up to 6 holds per body, at 0, 15, 30, 60, 90 and 110 deg flexion.
- Holds in every comparison (user decision 2026-12-18, after the M8c step 6 sanity failure): every method gets the 0 deg reference hold for free, as the calibration is made there. K counts the extra holds only; K = 0 means the reference hold only. The extra holds are added in this fixed order, decided before any result: 90, 30, 60, 110, 15 deg. The reference hold is part of every method's flexion band (4.7). Reason: with the reference hold last in the M8b order, holds only never had the 0 deg anchor, and the prior won at consistency 0 only by knowing that the correction is about 0 at the reference pose.
- Holds only (user decision 2026-12-18, after the second M8c step 6 sanity failure): piecewise linear between its holds, the reference hold included, in se(3) log coordinates, per component, holding the edge value outside its holds. No flat-prior spline: with two holds that spline stayed near 0 between them, so the prior won at K = 1 by knowing the curve is smooth, which every body shares at any consistency. The sanity row stays unchanged, K = 1 included. Diagnostic: on `skel_pop32` with every artefact amplitude 0 (STA off), does `prior_0` beat plain Kabsch? If yes, SKEL's own skinning gives a shared pattern at every consistency.
- Prior strength (user decision 2026-12-18, after the M8c sanity row passed with an overconfident prior: at consistency 0 on SKEL, prior + K holds was up to 1.5 x worse than holds only, while a well-calibrated prior should fall back to about holds only when bodies share no pattern): one scale tau multiplies the population covariance, and the residual noise level is fitted alongside. tau is chosen per fold by inner cross-validation over the fold's training bodies only (leave-bodies-out inside the training fold; objective: median |flexion error| plus median |varus error| of prior + K holds, averaged over K = 1, 2, 3); test bodies never influence it. Rows A and B use the tuned prior; row "A-untuned" (tau = 1) stays for transparency; the chosen tau per fold is reported. The posterior mean depends on tau and the noise scale s only through their ratio, so s is fitted, for each tau, by the maximum marginal likelihood of the inner-validation bodies' holds, and tau by the objective (grids and details in PROGRESS M8c).
- Residual on straight lines (user decision 2026-12-18, after the STA-off check: without STA, the tuned spline posterior was clearly worse than piecewise-linear holds only from K = 2 on, because it follows nearly exact holds less closely than straight lines between them): prior plus holds = L(flexion) + r(flexion), with L the piecewise-linear holds-only curve through the body's holds (reference hold included, edge value held outside) and r a learned residual. The population prior is over r = y - L as spline coefficients, fitted on the training bodies with their own holds (one residual prior per K, as L depends on the holds used). tau scales the residual prior (covariance x tau, mean x sqrt(tau), so that tau -> 0 gives exactly holds only; tested) and is tuned by the same inner cross-validation, on a grid widened to 1e-3 .. 1e5, with the count of fold choices at a grid edge reported. At K = 0, L is the constant through the reference hold (about 0), so the model reduces to the population curve. Rows: A (residual, all families), B (residual, same family), A-spline (the tuned spline posterior, for transparency); A-untuned stays in the CSV only. The sanity line is printed only for datasets with an explicit consistency of 0 (the key in their config file). Details in PROGRESS M8c.
- Prior strength per K (user decision 2026-12-18, after the M8c sanity row passed with the residual rows): rows A and B tune tau and the noise scale separately for each K, each with its own K-th residual prior, so the K = 0 prior keeps the shared SKEL skinning flexion pattern that one tau tuned on K = 1 to 3 dropped. tau = 0 is exactly holds only at every K (a test). The residual scaling (mean x sqrt(tau), covariance x tau), one residual prior per K, the constant L at K = 0 and the explicit consistency from `configs/datasets/<name>.json` are approved; each dataset's config hash must match the `config_hash` of its `dataset.json`.
- Oracle floor and holds saved (user decision 2026-12-18, after M8c step 7: at c = 0.9 and K = 2 row A equalled holds only): the step 6 table gets a row "oracle floor" (label CALIB_ORACLE, never a result), per test body the best flexion curve, same spline basis as the prior, fitted to its own true targets on its test motions with no holds limit, the lowest error a flexion-based correction could reach; and a column "holds saved", for rows A and B at K = 0 and 1 the smallest K at which holds only reaches the same median flexion error ("> 5" if never). The learning viewer takes `--rank-k` (default 2) and prints it on the page.
- K grid (user decision 2026-12-18, before the full M8c step 6 run): K = 0, 1, 2, 3, 4, 5 extra holds (4 added, the 110 deg hold), so holds saved is one exact number at every K up to 5.
- Prior strength per DOF (user decision 2026-12-18, after the M8c step 6 reading: at K = 0 on SKEL c05 and c09 row A improved flexion but worsened varus, 1.03 and 1.30 x holds only): rows A and B tune one tau per DOF and per K, by the same inner cross-validation; tau = 0 at a DOF is holds only in that DOF (a test).
- Oracle comparison (user decision 2026-12-18): the oracle floor stays a least-squares fit; every results table gets an RMSE column, and the comparison against the oracle is on RMSE and p95, not the median.
- Holds saved at K = 0 (user decision 2026-12-18): next to the integer count, the fraction of the first hold's gain, (holds only K0 - row) / (holds only K0 - holds only K1).
- Split of the M8c step 6 table (user decision 2026-12-18): 4-fold by body, stratified by family, so every body is tested once. Per row (A: all families, B: the test family), the prior is fitted once per fold. The 75 % win rule of the clear margin counts all test bodies pooled over the folds.
- M8c verdict (user, 2026-12-18; numbers from `output/calibrated_kabsch/consistency_dof/` at `3f71173`, synthetic, ASSUMED amplitudes and consistency, TRACKING-ONLY; one page in `docs/plan/M8C_RESULT.md`). On SKEL, the population prior (row A, tau per DOF and per K) at K = 0 recovers 18 to 73 % of the first extra hold's flexion gain in 10 of 12 family and consistency pairs. It does worse than holds only in nonlinear_flexion at c00 and c05 (-48 %, -14 %). From K = 1 on it is within 0.05 deg of holds only. No clear win. Holds only is close to the oracle floor in flexion RMSE: 0.06 to 0.33 deg above it at K = 1 and 0.04 to 0.11 deg from K = 3 on. So a flexion-only correction has no room left once one or two extra holds are taken. The room left is the varus tail (varus p95 0.47 to 1.92 deg above the oracle at K = 3) and hip_driven.
- Varus at K = 0 (user, 2026-12-18): carries QUALIFY. Row A's varus median is above holds only in 5 of 12 dataset and family pairs. The flexion correction leaks into varus through the joint-angle decomposition, so tau per DOF cannot separate the two.

---

## 6. Artefact families

All amplitudes ASSUMED. Each family is one file under `sim/artefacts/` and one registry entry. Every family is zero at pose 0, deterministic per seed, and independent of the other families' streams. A family's coefficients come from the body's `tissue` stream, its recording noise from the shard seed (section 5.5).

| Family | What changes | Why |
|---|---|---|
| `linear_rigid` | existing rigid slide, linear in flexion and hip change | baseline, kept for regression |
| `nonlinear_flexion` | rigid slide as a saturating curve of flexion | breaks the linear match with interp |
| `hip_driven` | thigh slide driven mainly by hip angle change | council: hip angle drives thigh STA |
| `hysteresis` | slide depends on direction and history of flexion | held out in the main split |
| `nonuniform` | smooth random deformation field per tattoo | the small non-rigid part |
| `press` | existing hand-press dent | occlusion-like events |
| `dropout` | tattoos missing in bursts | robustness |
| `depth_noise_d456` | ray-aligned noise, about 1 mm per pixel at 0.65 m | camera |
| `frame_error_d0` | rotation error of the reference bone frame | landmark digitisation |
| `hold_touch_noise` | noise on hold bone frames from touch error 0.3 to 1.0 mm | January realism |

Families combine: a dataset config lists a mix per shard.

Population consistency (M8c, user decision 2026-12-18). Reasoning from M8b (user, 2026-12-18): the holds fixed most of the error, but the population prior added nothing and its mean alone was worse than plain Kabsch. Cause: the M6 families draw each body's slide direction at random, so the population mean is about zero by construction and pretraining has nothing to learn. Real tissue tends to share a sliding pattern across people, differing mainly in amount. Hysteresis is a known limit of static holds: recorded, no change. So the skin families get `population_consistency` in [0, 1], ASSUMED, drawn with the body's tissue stream: 0 keeps today's per-body random direction (bit-identical, the default), 1 gives every body one shared population pattern scaled by a per-body amount, values in between blend the shared pattern with per-body variation. The learned prior can only help when the population shares a pattern; the M8c results table measures from which consistency on it beats holds only.

Implementation (M8c step 2, `sim/artefacts/base.py`): a body's slide coefficients are `sqrt(1 - c) * own + sqrt(c) * a * shared`. `own` is the body's draw from its tissue stream, as before. `shared` is the family's draw from a fixed population stream, the same in every dataset. `a` is the body's amount, log-normal from its tissue stream with E[a^2] = 1, ASSUMED spread 0.3, one per body for all families. Families: `linear_rigid`, `nonlinear_flexion`, `hip_driven`, `hysteresis`, and `nonuniform` (whose shared pattern is a whole random field). The saturation angle and the time constant stay the body's own. `press` draws nothing. A dataset config sets it for every family with the key `population_consistency`. At 0 the shard records and dataset hashes leave the key out, so datasets keep their bytes.

---

## 7. Experiments for the prototype

| ID | Question | Design | Output |
|---|---|---|---|
| E1 | Does the prior help, and at which K? | leave-bodies-out, K = 0, 1, 2, 3, 4, 5 extra holds besides the reference hold (5.5) | error vs K per method and DOF |
| E2 | Does the prior transfer to an unseen artefact family? | leave-family-out (train without `hysteresis`, test on `hysteresis`) | same curves, plus the gap to E1 |
| E3 | Does the prior hurt with almost no holds? | K = 1, mismatched family | method vs plain Kabsch, per DOF |
| E4 | Are the bands honest? | coverage of 68 and 95 percent intervals | coverage plot |
| E5 | How sensitive to hold quality? | touch noise 0.3, 0.5, 1.0 mm on holds | error vs noise |
| E6 | Frame error | D0 on, changes at matched flexion | absolute vs change errors |

E1 to E4 belong to the Christmas demo. E5 and E6 go to January.

---

## 8. Milestones

Each milestone fits one Claude Code session. The full acceptance criteria live in `artifacts/repo_kit/docs/plan/MILESTONES.md`.

| ID | Phase | Milestone | Depends on | Target day |
|---|---|---|---|---|
| M0 | 0 Safety net | Bootstrap: branch, venv, baseline test run, repo kit, `.gitignore` fix, Makefile, CI | none | Wed 16 |
| M1 | 0 | Lint and hygiene: ruff config, auto fixes, logging, script cross-imports, egg-info, run metadata | M0 | Thu 17 |
| M2 | 1 Viz split | `viz/` package skeleton, plots moved, CLI writes data only, architecture test | M1 | Thu 17 |
| M3 | 1 | Viewers moved, viewer math to `evaluation/diagnostics.py`, vendored JS, golden payload tests, Blender scene moved | M2 | Fri 18 |
| M4 | 2 Data at scale | Dataset shards and manifest, Trial conversion, round-trip tests | M1 | Fri 18 |
| M5 | 2 | Body population: stand-in shape parameters, SKEL betas sampling, anthropometric features | M4 | Sat 19 |
| M6 | 2 | Artefact family registry and the new families | M4 | Sat 19 |
| M7 | 2 | `generate` command, dataset configs, parallel generation, smoke dataset | M5, M6 | Sun 20 |
| M8 | 3 Correction | SE(3) log and exp with property tests, training targets | M7 | Sun 20 |
| M9 | Jan | Observable features, hip proxy, basis. Moved to January and merged with M18 (user, 2026-12-18, after M8c) | M8 | Jan wk 2 |
| M10 | 3 | CorrectionModel, population fit, save and load (after M8c: save and load of the fitted correction) | M8c | Mon 21 |
| M11 | 3 | Holds, posterior fine-tuning, CorrectionCalibration, estimator context, DOF uncertainty | M10 | Tue 22 |
| M12 | 4 Bench | Method registry, experiment config, splits, runner, results table | M11 | Tue 22 |
| M13 | 4 | Metrics: council policy, coverage, matched-flexion change errors, summary | M12 | Tue 22 |
| M14 | 4 | `knee_viz compare` figures and offline dashboard, correction-curve viewer | M13, M3 | Wed 23 |
| M15 | 5 Demo | `make demo`, `make demo-skel`, demo script, README, tag `v0.2-xmas` | M14 | Wed 23 |
| M16 | Jan | Landmark calibration: touches contract, divot holds, touch-noise model | M15 | Jan wk 1 |
| M17 | Jan | D456 recording adapter, time join, holds from touches | M16 | Jan wk 1 |
| M18 | Jan | Alternative methods: hip-centre factor, bone-fixed targets | M15 | Jan wk 2 |
| M19 | Jan | Physical test tooling: week-1 tests W1-a to W1-f | M17 | Jan wk 2 |
| M20 | Jan | Paper figure pipeline, results freeze | M18, M19 | Jan wk 3 |
| M21 | Jan | X-ray hold source interface (stub and contract only) | M16 | Jan wk 3 |

Critical path: M0, M1, M4, M5 and M6, M7, M8 to M13, M14, M15. After M8c (user, 2026-12-18): M8c, M10, M11, M12 and M13 leftovers, M14, M15; M9 moved to January (section 9). The viz split (M2, M3) runs off the critical path and is the first candidate for a cloud session.

---

## 9. Schedule

### Sprint to Christmas

| Day | Claude Code | Human (Jan) |
|---|---|---|
| Wed 16 | M0 (plan mode first, then auto) | Mac setup, copy SKEL files and the two lost docs, review M0 plan |
| Thu 17 | M1, M2 | Check `/usage` after M1, recalibrate the pace |
| Fri 18 | M3, M4 | Open the moved viewers offline, confirm they look the same |
| Sat 19 | M5, M6 | Run SKEL body sampling once locally, check a few bodies in Blender |
| Sun 20 | M7, M8 | Review artefact family plots, sanity-check ASSUMED amplitudes |
| Mon 21 | M9, M10 | Read the population fit output, decide basis size |
| Tue 22 | M11, M12, M13 | Review first E1 results |
| Wed 23 | M14, M15 | Dry run of the demo, tag the release |

Compressed path to the Wed 23 demo (user decision 2026-12-18, after M8c). M9 moves to January.
1. M10: save and load of the fitted correction.
2. M11: `CorrectionCalibration` in the estimator, with row A and tau per DOF and per K.
3. M12 and M13: only what is left, coverage and change errors.
4. M14: the dashboard, with the learning viewer and the consistency figure.
5. M15: `make demo`, `make demo-skel`, README, tag `v0.2-xmas`.

Rule of thumb for quota: after M1, note how much of the 5-hour window and the weekly cap one milestone used (`/usage`). If the weekly cap will not cover M15 by Wed 23, apply the reduced scope in section 11 at once, not on the last day.

### January

January in four weeks (user decision 2026-12-19, at the phase 3 close; replaces the earlier week table, which had M16 to M21 in full).

| Week | Work |
|---|---|
| 4 to 8 Jan | First: the tibia landmark fix and E12 (placement stress test), same session, right after the demo. Then E10 (skin deformation) and E7 (generator hold-out), both on the M12 runner. `/simplify` of phase 3 (moved here from the phase 3 close). |
| 11 to 15 Jan | E11 recordings. M16, M17 and M19 cut to what E11 needs: touches contract and divot holds (M16), D456 tattoo and pointer streams to a Trial with holds from touches (M17), divot repeatability check before the first volunteer (M19). |
| 18 to 22 Jan | E9 if CAMS-Knee has arrived, starting with the shared-slide analysis (per bone, split each marker's slide into the part shared by all markers on that bone and the rest). Otherwise more E11 volunteers. Then results freeze and paper figures (M20). |
| 25 to 31 Jan | Report and presentation. |

Cut list (user decision 2026-12-19). Recorded as future work, not built in January:

| Item | Reason |
|---|---|
| M18 bone-fixed printed targets | A second marker system on the bone needs its own hardware and ethics path; E11 answers the grade question with tattoos and pointer touches alone. |
| M21 X-ray hold source | No X-ray access in January; the hold source interface from M11 already leaves the slot. |
| Hip proxy (M9 merged into M18) | Only if week 1 ends early: E10 tests the observable skin signal first, the hip is one more input on the same runner. |
| Multi-patch estimator | Splits the cluster into patches per bone; the limit found so far is the slide shared by all skin on a bone, which more patches on the same skin cannot see. |
| Skin-shape fitting | Fits the skin surface instead of points; a large build whose gain over the deformation features of E10 is unknown until E10 has run. |
| OSSO body model | Another bone-from-body-shape model would change the generator, not the question; E7 covers generator dependence with the two generators there are. |

M9 and M18 merged (user decision 2026-12-18, after M8c): M18 now includes the hip proxy features from M9. Test: row A with the hip proxy must pass the clear-win rule (5.5) on hip_driven at K >= 1. Cut to "only if week 1 ends early" (user, 2026-12-19, cut list above).

January experiments (user decision 2026-12-18). These are recorded only and have not been run.

| ID | Question | Design | Status |
|---|---|---|---|
| E7 | Does the prior hold up when the generator changes? | Generator hold-out: leave one artefact family out; fit on the stand-in and test on SKEL, then the other way round; shift the STA amplitudes between fit and test. | planned |
| E8 | Does the prior hold up when the tattoo layout changes? | Fit on the default layout. Test on fewer tattoos, a shifted band and an anterior band. First step: make the band limits and the camera position dataset settings. | planned |
| E9 | Does it work on real knees? | CAMS-Knee: use a subset of the skin markers as tattoos and the fluoroscopy as truth. Public fallback: Knee Grand Challenge on SimTK. External data never goes inside the repo. E9 reads its data path from a config setting. | BLOCKED: data access requested |
| E10 | Does skin deformation carry bone information? | See "E10" below. | planned (user, 2026-12-19) |
| E11 | Does holds only beat row A on a real leg? | See "E11" below. | planned (user, 2026-12-19) |
| E12 | How do tattoo count and distance from the joint change the error? | See "E12" in section 9 (count and distance sweeps). | planned (user, 2026-12-19), right after the demo |

E9 addition (user, 2026-12-19): start with the shared-slide analysis. Per bone, split each marker's slide (marker position in the bone frame minus its calibration position) into the part shared by all markers on that bone (the rigid motion of the whole cluster) and the rest.

### Project goal for the grade (user, 2026-12-19)

Answer one question: **what does the skin tell us about the bone, and what beats it?**

Findings so far (all SYNTHETIC, ASSUMED amplitudes, TRACKING-ONLY; source `docs/plan/M8C_RESULT.md` and `PROGRESS.md` M8c):
- One hold at 90 deg removes most of the simulated error.
- The population prior replaces up to three quarters of one hold at K = 0 and adds nothing measurable from K = 1 on.
- The error left between holds does not depend on knee angle alone (the oracle floor, a per-body best curve over flexion, stays above zero).
- The limit is the slide shared by all observed skin on a bone: a rigid slide of the whole cluster is invisible to the Kabsch fit.

The written story is `docs/plan/STORY.md`.

### E10: does skin deformation carry bone information? (user, 2026-12-19)

- Inputs per frame and bone, from the tattoos only, never truth: stretch along and around the leg and shear (affine fit of the observed cluster against the calibration shape, then polar decomposition of the linear part), out-of-plane bending, Kabsch residual RMS, sign of the flexion velocity.
- Arms, same holds, splits and bodies: holds only; row A with knee angle only; row A plus deformation; row A plus deformation plus direction of motion. The arms are feature sets on the M12 runner.
- Controls:
  - Negative, replaced by two controls (user, 2026-12-19; "fade band off" changes no tattoo track, M12 finding in `PROGRESS.md`):
    - Control 1, strict: a new skin source `bone_fixed`. Each tattoo's pose-0 position in its bone frame moves with the true bone, then gets the segment's slide, identical for every tattoo on the segment. No SKEL skinning, no `nonuniform`, no `press`. Depth noise and dropout on. Deformation inputs must give zero gain here; a gain means a leak: stop and fix it first.
    - Control 2 (the user's proposal): SKEL skin, the four slide families, depth noise and dropout, no `nonuniform` and no `press`, plus a new slide-family switch giving every tattoo site on a segment exactly the same slide (off by default and absent from the records when off, so existing data stays byte-identical). Label: a gain here reflects joint information from SKEL skinning, not slide.
  - Shuffle: the deformation inputs shuffled between frames of the same body. The gain must vanish.
  - Positive: the hysteresis family. Direction of motion must help.
- Measures: error per DOF and K, by knee-angle band (M13 bands), clear-win rule (5.5) against row A with knee angle only.
- Caveat: in simulation the generator decides the link between deformation and slide. A gain in E10 shows the method can use the link where it exists, not that real skin has it.
- Main dataset (user, 2026-12-19, after M13b step 5b): SKEL skin is confounded by skinning (strict sta_off, every skin artefact off: Kabsch 4.40 deg flexion RMSE against 5.55 with all artefacts on, `PROGRESS.md` M13b step 5b). The main E10 dataset is therefore `bone_fixed` skin plus the four slide families (control 1 style with the families on); SKEL-skin datasets stay as a secondary check.
- Caveat (user, 2026-12-19): a SKEL skin vertex is a point on a fitted surface, not a material point of skin like a tattoo; its motion under skinning is not skin motion.
- Caveat (user, 2026-12-19): with the strict placement, tattoos are points inside mesh triangles that move by linear interpolation, so the simulator shows no skin deformation finer than the mesh edge length (about 30 mm on the thigh). An E10 null result on SKEL means no information at that scale, not none in the skin.

### E11: real-leg pilot (user, 2026-12-19)

- 1 to 3 volunteers, Intel RealSense D456, tattoos or stickers, pointer touches on the bones at six knee angles.
- Some angles serve as holds, the rest as hidden truth, rotated through every assignment.
- Compare holds only against row A, per DOF.
- Needs from January: M16 (touches, divot holds), M17 (D456 adapter), M19 (divot repeatability), each cut to what E11 needs.

### M13 additions (user, 2026-12-19)

- Error per knee-angle band for every method next to the pooled numbers. Bands in deg: -5 to 15, 15 to 30, 30 to 45, 45 to 60, 60 to 75, 75 to 90, 90 to 105.
- An angle-space oracle floor: per body, the best curve over flexion fitted to the flexion and varus errors themselves. Labelled CALIB_ORACLE, a reference, never a result.

### Strict tattoo placement and honest uncertainty (user, 2026-12-19, before M14)

- Placement follows the council's strictest site rules (report 02, section A2.7), decided from surgical constraints, not from error results; when in doubt, exclude. Femur: distal lateral thigh over the iliotibial band, 80 to 150 mm above the joint line, normals lateral to anterolateral only (no medial or anterior thigh: incision and quadriceps; no proximal thigh: tourniquet; no condyles; no posterior thigh). Tibia: anteromedial face, middle third of the tibia length only, normals anteromedial only (no upper shank, distal third, malleoli, calf, lateral shank). Two cameras: lateral for the thigh, anteromedial for the shank; every tattoo faces its camera within 60 deg in every pose. Fewer than 6 admissible sites on a segment of any body: stop and report, never relax the rules. Numeric reading of the words: `PROGRESS.md` M13b.
- Sites are surface points inside mesh triangles (barycentric, moving by interpolation of the triangle's vertices), the rules evaluated per point with interpolated normals; 8 tattoos per segment by farthest-point sampling, at least 15 mm apart. Stop if fewer than 6 points at 15 mm spacing fit on any body; fewer femur tattoos only on the user's decision (user, 2026-12-19; the vertex count of `PROGRESS.md` M13b had the femur below 6 sites on 29 of 32 bodies).
- Motion for supine knee replacement (user, 2026-12-19): the foot stays on the table (flexion pad at 90 deg, bar at 20 deg, Harris and Oni 2024), so the hip flexes with the knee. `screw_home` (hip at 0, knee to 90 deg) is unrealistic there and removed the whole tibia region from the anteromedial camera on all 32 bodies. Preset `screw_home_supine`: the knee path of `screw_home`, hip flexion 0.5 deg per deg of knee flexion as in `exam`. The `_strict` datasets use it instead of `screw_home`; the old preset and datasets stay unchanged. Site rules and stop rule unchanged.
- Old-against-strict comparisons use `exam` and `random` only (unchanged in both). `screw_home_supine` is reported on its own.
- Demo fallback: if the E0 table on `_strict` and the coverage fix are not done by Monday evening (2026-12-21), the demo uses the old datasets plus one slide on strict placement in progress.
- Datasets with this placement carry the suffix `_strict`. MAIN_DATASET moves to them only if the M8c conclusions hold there (prior helps at K = 0 only, holds only near the floor from K = 1).
- Uncertainty: predictive sd = sqrt(posterior variance + noise variance), noise variance per DOF, K and knee-angle band from the error spread of holds only on the training bodies (inner cross-validation). Target coverage on test bodies: 68 % band 60 to 76 %, 95 % band 90 to 98 %.
- Coverage accepted for the demo (user, 2026-12-19, after M13b step 5): the noise comes from row A's own inner cross-validation errors (not holds only, which would count the between-holds error twice); the 95 % band is in target, the 68 % band too wide on c00 from heavy tails, the bands are not calibrated per family; inner fits reuse the outer tau (approved). Quantile intervals per band are the January fix.
- Shared error (user, 2026-12-19, after M13b step 5b): on the strict layout most simulated error is SKEL skin deformation, shared by all bodies; the K = 0 prior gain is the prior learning that pattern. Whether real legs share such a pattern is untested.
- Change errors pair frames by first-pass flexion (approved). M14 close runs `/code-review` only; `/simplify` stays in January week 1.

### M14 for the demo (user, 2026-12-19)

- Placement tightening, decided now, applied after the demo: femur lowest tattoo at least 50 mm above the lateral femoral epicondyle; tibia highest tattoo at least 50 mm below the tibial tuberosity (skin over the condyles excluded, the incision ends at the tubercle). Landmarks from the SKEL bone meshes per body. M14 measures only (`PROGRESS.md` M14 step 2); no regeneration before the demo.
- The learning viewer shows all six DOF errors and the knee joint centre position error, each with its council badge (flexion REPORT, varus QUALIFY, IE CHANGE ONLY, translations WITHHOLD). Diagnostic display, not a result.
- Placement landmark decision (user, 2026-12-19, after M14 step 2):
  - Femur: the strict placement passes the 50 mm rule on all 32 bodies (lowest tattoo 77.6 to 81.0 mm above the lateral epicondyle along the femur axis). No change.
  - Tibia, applied after the demo: tuberosity = the most anterior point relative to the tibia shaft (definition T1 of `PROGRESS.md` M14 step 2, the strictest). New rule on top of the middle-third rule: highest tibia tattoo at least 50 mm below this point. Re-place the failing bodies (8 of 32 at M14 step 2), stop rule unchanged (fewer than 6 sites at 15 mm spacing: stop and report, never relax), then regenerate the `_strict` datasets.

### E12: placement stress test (user, 2026-12-19)

Runs right after the demo, in the same session as the tibia landmark fix above. Recorded only, not run. A first look exists since 2026-12-25: five placements and tattoos to switch off on the demo page (M15d in `PROGRESS.md`). It does not replace the sweeps below.
- Count sweep: 3, 4, 6, 8, 12, 16 tattoos per segment at the strict bands, all from one 16-tattoo dataset by farthest-point prefixes (15 mm spacing kept; report each body's maximum count, never relax the spacing).
- Distance sweep, 8 tattoos per segment: femur lowest tattoo at 50, 80, 110, 140, 170, 200, 400, 600 mm above the lateral epicondyle, as far as the thigh reaches (tibia unchanged); tibia band moved from 0.2 to 0.4 up to 0.6 to 0.9 of the tibia length (femur unchanged).
- Settings past the tourniquet (femur) or the stockinette (tibia) carry the label "beyond surgical limit, stress test only".
- Skin sources: SKEL skin, and `bone_fixed` skin plus the four slide families, for both sweeps.
- Measures: Kabsch, holds only at K = 1, row A at K = 0; all six DOFs and the joint centre error; skinning distortion.
- Limit: the smallest count where more tattoos improve the error by less than 5 %.
- Figures: error vs count and error vs distance, the realistic range shaded, the stress range hatched. Caption caveat: real slide likely grows towards the hip (Stagni 2005, Barre 2015); this is not modelled.

---

## 10. Testing strategy

- Fast suite under 90 seconds in CI, checked at milestone close (user, 2026-12-19; was 60 s): `make test-fast` (`pytest -m "not slow"`). The Stop hook and CI run this.
- Slow marker for generation and full experiments.
- Regression: today's oracle and multi-pose runs on two stand-in trials, `estimates.csv` compared exactly after every milestone up to M11.
- Golden payloads: viewer JSON payloads recorded before the viz move, compared after.
- Property tests: `se3_exp(se3_log(T)) == T`, inverse, composition, near-identity and near-pi cases.
- Statistical tests: population fit recovers known parameters, posterior equals prior with zero holds, holds-only equals least squares.
- Architecture tests: the layer table above, plus "no `knee_viz` import anywhere in `calibrated_kabsch`".
- Data tests: shard round trip, manifest consistency, determinism per seed.

---

## 11. Risks and reduced scope

| Risk | Sign | Response |
|---|---|---|
| Pro quota runs out | `/usage` after M1 shows a milestone takes most of a 5-hour window | Cut list below, or a one-month Max upgrade (your decision) |
| Regression in existing results | regression test fails | Stop, fix before new features |
| SKEL betas sampling breaks the export | export check fails | Ship the stand-in population for Christmas, SKEL after |
| Correction overfits the simulator | E2 gap large | Report the gap. This is a finding, not a failure. |
| Uncertainty miscalibrated | coverage far from nominal | Inflate noise by a held-out calibration factor, report both |
| Demo machine offline | blank viewers | M3 vendors JS |

Cut list, in order (cut from the top):

1. M14 dashboard: static PNG figures instead of an HTML dashboard.
2. M3 viewer move: keep old viewers working in place, move only plots. Viz folder rule still holds for all new code.
3. SKEL population in M5: stand-in bodies only, SKEL average body as a single extra test body.
4. Families in M6: keep `linear_rigid`, `nonlinear_flexion`, `hysteresis`, `depth_noise_d456`.
5. E4 coverage: report bands without the coverage check.

Never cut: M0, M1, the regression test, M8 to M13, labels.

---

## 12. Branch and tag strategy

- Sprint branch `prototype/learned-correction` from `skel-6dof`. It stays fully separate: nothing merges into `skel-6dof` or `main` until the user decides (policy since M1b, 16 Dec 2026).
- One commit per milestone, message `M<n>: <title>`, pushed at once.
- No new PRs and no merges. PR #1 (Phase 0) is a draft, a review window only.
- At the end of each phase (after M1, M3, M7, M11, M14, M15): run `/code-review` and `/simplify`, record both in `PROGRESS.md`, then push an annotated tag `phase-<n>-done` on the last milestone commit of the phase.
- `main` and `skel-6dof` receive no direct pushes, and `gh pr merge` is not allowed. Deny rules in `.claude/settings.json` enforce this.
- Tag `v0.2-xmas` at M15.
- Teammate code (root `scripts/`, `run_knee_bend.py`): change only where a milestone needs a change, keep commands in `README.md` working.

---

## 13. Open decisions for you

| Decision | Recommendation |
|---|---|
| Keep `calibrated_kabsch` as the main package name | Yes. A rename costs a day and buys nothing for the paper. |
| JSON or YAML configs | JSON. The repo already uses JSON configs, and no new dependency is needed. |
| Neural network comparison | Skip for Christmas. Add only if E1 shows the linear basis leaves structure in the residuals. |
| Max upgrade for the sprint week | Decide after M1 from `/usage`. |
| Where SKEL population runs | Locally only. Never upload licensed files to a cloud session. |
| Merge `viz/` into the same pyproject | No. A separate `viz/pyproject.toml` makes the one-way dependency visible. |

---

## 14. How to execute this plan with Claude Code

Summary of `artifacts/CLAUDE_CODE_SETUP_GUIDE.md`:

1. Local Claude Code in VS Code on the Mac. Auto mode after the first plan review.
2. One milestone per context. `/clear` between milestones.
3. Guard rails: `CLAUDE.md`, deny rules, a format hook, a stop hook running the fast checks, a reviewer subagent.
4. State lives in `docs/plan/PROGRESS.md`. After a usage limit, paste the resume line.
5. Cloud sessions only for SKEL-free milestones, never in parallel with a local session on the same milestone.

Start with `artifacts/00_START_HERE.md`, then `artifacts/KICKOFF_PROMPT.md`.

---

## 15. Repository integrity record for this task

- Access: read-only `git ls-remote` against both GitHub repos, and the immutable local snapshot from the council run.
- Revision inspected: `skel-6dof` at `a32a3b8e762125c8e017140bdd5c56ce1c697449`. Remote head unchanged at the start of this task (16 Dec 2026, 15:58 UTC).
- Snapshot hashes matched the start manifest.
- No repository code was executed. Static tools (ruff, radon) ran from a scratchpad venv with caches off.
- No prohibited operation is known.
- Output directory: `/home/user/knee_prototype_plan_2026-12-16/`.
