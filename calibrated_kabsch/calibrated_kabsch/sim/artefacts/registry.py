"""The artefact families in one dict, their JSON configs, labels, and how a shard applies them.

A family config (configs/artefacts/<family>.json) holds family, label, params and notes. The label and
the note of every parameter say ASSUMED, so no amplitude can pass as measured.

Seeds (tissue seed rule): make_artefact gives a skin family the body seed and a marker or
holds family the shard seed, so every shard of a body gets the same skin coefficients and its own noise.
A slide family with population_consistency > 0 blends in the shared population pattern (base.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from calibrated_kabsch.data.dataset import ARTEFACT_LABEL, Artefact
from calibrated_kabsch.sim.artefacts import (
    depth_noise_d456,
    dropout,
    frame_error_d0,
    hip_driven,
    hold_touch_noise,
    hysteresis,
    linear_rigid,
    nonlinear_flexion,
    nonuniform,
    press,
)
from calibrated_kabsch.sim.artefacts.base import (
    CONSISTENCY,
    SHARED_SLIDE,
    SHARED_SLIDE_LABEL,
    HoldFamily,
    MarkerContext,
    MarkerFamily,
    Markers,
    SkinFamily,
    SkinMotion,
    body_amount,
    consistency_of,
    consistency_weights,
    family_rng,
    family_seed,
    pattern_rng,
    shared_slide,
    tissue_linked,
    tissue_scale,
    with_consistency,
    with_tissue_link,
)
from calibrated_kabsch.sim.motion_table import validate_motion_table
from calibrated_kabsch.sim.skin_cover import BodyCover

FAMILIES: dict[str, SkinFamily | MarkerFamily | HoldFamily] = {
    module.FAMILY.name: module.FAMILY
    for module in (
        linear_rigid,
        nonlinear_flexion,
        hip_driven,
        hysteresis,
        nonuniform,
        press,
        dropout,
        depth_noise_d456,
        frame_error_d0,
        hold_touch_noise,
    )
}


def get_family(name: str) -> SkinFamily | MarkerFamily | HoldFamily:
    if name not in FAMILIES:
        raise ValueError(f'unknown artefact family {name!r}, expected one of {sorted(FAMILIES)}')
    return FAMILIES[name]


def params_from_dict(name: str, values: dict):
    """The family's Params from a dict; unknown keys are an error, missing keys take the defaults."""
    params_type = get_family(name).params
    known = {f.name for f in fields(params_type)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f'{name}: unknown parameters {unknown}, expected some of {sorted(known)}')
    return params_type(**values)


def load_family_config(path: str | Path) -> tuple[str, object]:
    """(family name, Params) from a family config; checks that the label and every note say ASSUMED."""
    path = Path(path)
    values = json.loads(path.read_text())
    name = values.get('family', '')
    params = params_from_dict(name, values.get('params', {}))
    problems = []
    if values.get('kind', get_family(name).kind) != get_family(name).kind:
        problems.append(f"kind {values['kind']!r}, but {name} is a {get_family(name).kind} family")
    if 'ASSUMED' not in values.get('label', ''):
        problems.append("the label must say 'ASSUMED'")
    notes = values.get('notes', {})
    for key in asdict(params):
        if key == SHARED_SLIDE and not shared_slide(params):
            continue  # a switch, off: no tissue value to note
        if 'ASSUMED' not in notes.get(key, ''):
            problems.append(f"the note of {key!r} must say 'ASSUMED'")
    if problems:
        raise ValueError(f'{path}: ' + '; '.join(problems))
    return name, params


def config_paths(path: str | Path) -> list[Path]:
    """A family config, or every *.json in a folder of them, sorted."""
    path = Path(path)
    paths = sorted(path.glob('*.json')) if path.is_dir() else [path]
    if not paths:
        raise ValueError(f'{path}: no family config (*.json)')
    return paths


def scaled(name: str, params, factor: float):
    """params with every amplitude of the family times factor; 0 switches the artefact off."""
    return replace(params, **{key: getattr(params, key) * factor for key in get_family(name).amplitudes})


def params_record(params) -> dict:
    """The family's settings as stored in shard records and hashed in dataset configs: asdict(params), but
    without population_consistency at 0 and shared_slide off, so the records and hashes of older datasets stay
    the same."""
    values = asdict(params)
    if values.get(CONSISTENCY) == 0.0:
        del values[CONSISTENCY]
    if values.get(SHARED_SLIDE) is False:
        del values[SHARED_SLIDE]
    return values


def artefact_label(params) -> str:
    """ARTEFACT_LABEL, plus TISSUE_LINK_LABEL with the tissue link on, the population consistency if above 0 and
    SHARED_SLIDE_LABEL with shared_slide on."""
    label = with_consistency(with_tissue_link(ARTEFACT_LABEL, tissue_linked(params)), consistency_of(params))
    return f'{label}; {SHARED_SLIDE_LABEL}' if shared_slide(params) else label


def make_artefact(name: str, params, body_seed: int, shard_seed: int) -> Artefact:
    """The shard record of one family. A skin family keeps the body seed, a marker or holds family the
    shard seed (tissue seed rule)."""
    seed = family_seed(get_family(name).kind, body_seed, shard_seed)
    return Artefact(family=name, params=params_record(params), seed=seed, label=artefact_label(params))


def skin_coefficients(name: str, params, body_seed: int) -> dict:
    """A skin family's coefficients of one body: from the body seed's tissue stream, blended with the shared
    population pattern when population_consistency is above 0 (base.py). At 0 nothing else is drawn."""
    family = get_family(name)
    own = family.coefficients(params, family_rng(name, family.kind, body_seed))
    consistency = consistency_of(params)
    if consistency == 0.0:
        return own
    if family.blend is None:
        raise ValueError(f'{name} has no population pattern to blend')
    shared = family.coefficients(params, pattern_rng(name))
    return family.blend(own, shared, *consistency_weights(consistency, body_amount(body_seed)))


def skin_displacement(
    name: str, params, motion: SkinMotion, body_seed: int, anthropometrics: dict[str, float] | None = None
) -> np.ndarray:
    """(P, V, 3) metres: one skin family on one body. anthropometrics: needed with the tissue link on."""
    family = get_family(name)
    if family.kind != 'skin':
        raise ValueError(f'{name} is a {family.kind} family, not a skin family')
    motion = SkinMotion(motion.npz, validate_motion_table(motion.table), motion.side, motion.fps, motion.sites)
    scale = tissue_scale(tissue_linked(params), anthropometrics)
    return family.displacement(motion, params, skin_coefficients(name, params, body_seed), scale)


def _of_kind(artefacts: list[Artefact], kind: str) -> list[tuple[Artefact, object]]:
    return [(a, params_from_dict(a.family, a.params)) for a in artefacts if get_family(a.family).kind == kind]


def apply_skin(
    motion: SkinMotion,
    artefacts: list[Artefact],
    anthropometrics: dict[str, float] | None = None,
    cover: BodyCover | None = None,
) -> dict:
    """The npz with the skin families of the records added: skin_verts = skin_verts_no_sta + their sum,
    plus artefact_displacement (P, V, 3) and artefacts (JSON of the records). Bones and every other array
    are unchanged. Refuses an npz that already carries the sta_field STA (the families replace it).
    cover: keeps the bone under the skin (sim/skin_cover.py); the npz is then the one of BodyCover.at_rest."""
    if 'sta_displacement' in motion.npz:
        raise ValueError('the npz already has the sta_field STA; apply the families to an npz without it')
    skin = np.asarray(motion.npz['skin_verts_no_sta'], dtype=float)
    total = np.zeros_like(skin)
    for artefact, params in _of_kind(artefacts, 'skin'):
        moved = skin_displacement(artefact.family, params, motion, artefact.seed, anthropometrics)
        moves_segment = hasattr(params, SHARED_SLIDE)  # the slide families shift the skin of a whole segment
        if cover is not None and moves_segment:
            moved = cover.slide(motion.npz, artefact.family, moved)
        total += moved
    if cover is not None:
        total = cover.last_push(motion.npz, total)
    out = dict(motion.npz)
    out.update(
        skin_verts=skin + total,
        artefact_displacement=total,
        artefacts=json.dumps([asdict(a) for a in artefacts], sort_keys=True),
    )
    return out


def apply_markers(markers: Markers, artefacts: list[Artefact], context: MarkerContext | None = None) -> Markers:
    """The marker families of the records, in their order, each from its record's seed (the shard seed)."""
    context = context or MarkerContext()
    for artefact, params in _of_kind(artefacts, 'markers'):
        rng = family_rng(artefact.family, 'markers', artefact.seed)
        markers = get_family(artefact.family).apply(markers, params, rng, context)
    return markers


def apply_holds(bone_frames: dict[str, np.ndarray], artefacts: list[Artefact]) -> dict[str, np.ndarray]:
    """The holds families of the records, in their order, on measured hold frames {segment: (K, 4, 4)}."""
    for artefact, params in _of_kind(artefacts, 'holds'):
        rng = family_rng(artefact.family, 'holds', artefact.seed)
        bone_frames = get_family(artefact.family).apply(bone_frames, params, rng)
    return bone_frames
