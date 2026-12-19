"""Body populations: seeded stand-in shapes and SKEL betas, as Body records (data/dataset.py).

Seeds (MASTER_PLAN 5.5):
- sample_bodies(n, generator, seed) gives body i the seed body_seed(seed, generator, i), from numpy's
  SeedSequence. A larger population starts with the same bodies, and the stand-in and SKEL populations of
  one seed share no seed.
- A body seed feeds independent streams (body_rng): 'shape' draws the SKEL betas or the stand-in shape,
  'tissue' the artefact coefficients (M6). So the holds shard and the motion shards of one body share the
  same tissue. Per-shard seeds draw only recording noise (camera noise, dropout).

SKEL betas (user decision, 2026-12-17): standard normal times betas_std, clipped at +-BETAS_CLIP, seeded per
body; genders alternate, male first. A SKEL body is measured after its export (measured), because its mesh
needs the licensed SKEL model (scripts/knee_bend_export.py).

Stand-in shapes, ASSUMED ranges: femur and tibia length uniform within +-LENGTH_SPREAD_M of the defaults;
the thigh radii and the calf radii each scaled by one factor, uniform in RADIUS_SCALE, so each segment keeps
its taper. A stand-in body is measured at once on its right-leg rest mesh (sim/anthropometrics.py).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from calibrated_kabsch.data.dataset import BODY_GENERATORS, SKEL_GENDERS, Body
from calibrated_kabsch.sim.anthropometrics import measure_export
from calibrated_kabsch.sim.motion_presets import empty_table
from calibrated_kabsch.sim.standin import StandinShape, standin_arrays

BODY_STREAMS = ('shape', 'tissue')
N_BETAS = 10  # SKEL's shape coefficients
BETAS_CLIP = 2.5
LENGTH_SPREAD_M = 0.04
RADIUS_SCALE = (0.85, 1.15)


def derived_seed(*entropy: int) -> int:
    """An int below 2**32 from the ints of entropy (numpy SeedSequence): equal entropy, equal seed."""
    return int(np.random.SeedSequence([int(value) for value in entropy]).generate_state(1)[0])


def body_seed(population_seed: int, generator: str, index: int) -> int:
    """The seed of body `index` of a population: an int below 2**32, the same for every population size."""
    return derived_seed(population_seed, BODY_GENERATORS.index(generator), index)


def body_rng(seed: int, stream: str, *key: int) -> np.random.Generator:
    """The generator of one stream ('shape' or 'tissue') of a body seed, or of its child `key` (an artefact
    family's own stream). Streams are independent."""
    spawn_key = (BODY_STREAMS.index(stream), *key)
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=spawn_key))


def draw_betas(seed: int, std: float = 1.0, n_betas: int = N_BETAS) -> np.ndarray:
    """SKEL betas of a body seed: std times standard normal, clipped at +-BETAS_CLIP. (n_betas,) float64."""
    return np.clip(std * body_rng(seed, 'shape').standard_normal(n_betas), -BETAS_CLIP, BETAS_CLIP)


def draw_standin_shape(seed: int) -> StandinShape:
    """The stand-in shape of a body seed (module docstring, ASSUMED ranges)."""
    rng = body_rng(seed, 'shape')
    default = StandinShape()
    femur_delta, tibia_delta = rng.uniform(-LENGTH_SPREAD_M, LENGTH_SPREAD_M, 2)
    thigh_scale, calf_scale = rng.uniform(*RADIUS_SCALE, 2)
    return StandinShape(
        femur_length_m=default.femur_length_m + femur_delta,
        tibia_length_m=default.tibia_length_m + tibia_delta,
        thigh_radius_knee_m=default.thigh_radius_knee_m * thigh_scale,
        thigh_radius_hip_m=default.thigh_radius_hip_m * thigh_scale,
        calf_radius_ankle_m=default.calf_radius_ankle_m * calf_scale,
        calf_radius_knee_m=default.calf_radius_knee_m * calf_scale,
    )


def standin_body(body_id: str, seed: int | None, shape: StandinShape | None = None) -> Body:
    """A stand-in body, measured on its right-leg rest mesh. shape: default StandinShape() when None."""
    shape = shape or StandinShape()
    rest = standin_arrays('right', motion=empty_table(1), dtype=np.float64, shape=shape)
    return Body(
        body_id,
        'standin',
        'standin',
        shape=dataclasses.asdict(shape),
        anthropometrics=measure_export(rest),
        seed=seed,
    )


def measured(body: Body, npz: dict) -> Body:
    """The body with the anthropometrics measured on its export (io.load_npz), e.g. a SKEL body after
    scripts/knee_bend_export.py. The export must be of this body: its gender and betas are checked."""
    betas = np.asarray(npz['betas'], dtype=float) if body.generator == 'skel' else np.array([])
    if str(npz['gender']) != body.gender or not np.allclose(betas, body.betas, atol=1e-6):
        raise ValueError(f'the export ({npz["gender"]}, betas {np.round(betas, 3)}) is not body {body.body_id}')
    return dataclasses.replace(body, anthropometrics=measure_export(npz))


def population_body(generator: str, seed: int, index: int, betas_std: float = 1.0) -> Body:
    """Body `index` of a population: sample_bodies(n, generator, seed, betas_std)[index] for any n > index."""
    if generator not in BODY_GENERATORS:
        raise ValueError(f'generator {generator!r}, expected one of {BODY_GENERATORS}')
    body_id, seed_i = f'{generator}_{index:03d}', body_seed(seed, generator, index)
    if generator == 'standin':
        return standin_body(body_id, seed_i, draw_standin_shape(seed_i))
    gender = SKEL_GENDERS[index % len(SKEL_GENDERS)]
    return Body(body_id, 'skel', gender, betas=tuple(draw_betas(seed_i, betas_std)), seed=seed_i)


def sample_bodies(n: int, generator: str, seed: int, betas_std: float = 1.0) -> list[Body]:
    """n body records of a population (module docstring).

    Args:
        n: number of bodies.
        generator: 'standin' or 'skel'.
        seed: population seed (>= 0).
        betas_std: SKEL only, the standard deviation of the betas before clipping.

    Returns:
        Bodies standin_000, ... (measured) or skel_000, ... (gender and betas; measure them on their
        exports with `measured`).
    """
    return [population_body(generator, seed, index, betas_std) for index in range(n)]
