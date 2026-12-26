"""Dataset configs (configs/datasets/<name>.json) for `python -m calibrated_kabsch generate` (sim/generate.py).

Keys (all but name, label, generator, n_bodies, motions and mixes have defaults):

    extends                 optional: another config of the same folder. Its values hold unless this file gives its
                            own (null: takes a value away); name and label are never taken over
    name                    dataset name; the default output folder is output/calibrated_kabsch/datasets/<name>/
    label                   the caveat every shard keeps; must say 'synthetic' and 'ASSUMED'
    generator               'standin' or 'skel' (SKEL needs torch, skel and the licensed models in models/skel/)
    n_bodies                bodies standin_000, ... or skel_000, ... (sim/population.population_body)
    population_seed         body seeds (sim/population.body_seed), default 0
    betas_std               SKEL only: std of the betas before the +-2.5 clip, default 1
    side                    'right' (default) or 'left'
    motions                 motion presets (sim/motion_presets.PRESETS) each body performs; every body also gets
                            one holds shard (motion calibration_holds), which is not listed here
    motion_seed             seed of the 'random' preset, the same motion for every body; default 0
    hold_flexions_deg       flexion of each hold of the holds shard, deg, in the order visited, the first 0;
                            default [0, 30, 60, 90] (motion_presets.CALIBRATION_HOLD_FLEXIONS_DEG). Changes
                            only the holds shards: the motion shards' data do not depend on it
    mixes                   artefact mixes, each a list of family names (sim/artefacts/). Body i gets mix
                            i mod len(mixes) in all its shards, its holds shard included, so each body has one
                            tissue (tissue seed rule). Holds families are refused: they act on
                            measured hold bone frames, which no dataset has yet.
    artefact_configs        folder of the family configs, relative to the repo; default configs/artefacts
    population_consistency  optional, 0 to 1, ASSUMED: sets population_consistency of every family of the mixes
                            that has one (sim/artefacts/base.py), over the family configs; above 0 the
                            dataset label (and so every shard label) says it. Absent: the family configs' values
    skin_scale              optional factor on the amplitudes of every skin family of the mixes; 0: no skin motion
    recording_scale         optional factor on the amplitudes of every marker family (depth noise, dropout rate)
    recording_seed          root of the shard seeds, which draw only recording noise; default 0
    n_tattoos_per_segment   default 8
    split                   {"test_fraction": 0.25, "seed": 0}: the default body split, tagged in the manifest
    skin_source             'skel' (default: the skinned mesh) or 'bone_fixed' (sim/skin_source.py: every vertex
                            carried rigidly by its bone, no skinning). Out of the records at 'skel'
    shared_slide            optional, true: sets shared_slide in every slide family of the mixes (every tattoo
                            site of a segment gets the same slide; base.slide_weights; E10 controls). The labels
                            say it. Absent or false: out of the records, the data unchanged
    placement               optional: the strict tattoo placement rules (sim/placement.py: sectors, distance bands,
                            two cameras, surface points, spacing). Absent: today's layout, out of the records
    layout_from             optional: a dataset (name or folder) with the same bodies, whose tattoo spots and cameras are
                            taken as they are. For motions a fixed camera cannot follow: its view of them is not
                            checked. Absent: out of the records
    skin_cover              optional: keep the bone under the skin (sim/skin_cover.py: minimum thicknesses, slide
                            limits). Tattoo spots do not depend on it. Absent: the skin as it is, out of the records
    fitted_skin             optional, needs skin_cover: the second skin model, fitted to measured legs
                            (sim/fitted_skin.py: how much of SKEL's skin movement stays, size of the slides). Tattoo
                            spots do not depend on it. Absent: the original skin model, out of the records

The resolved config (to_dict: every value, the family parameters instead of the folder) goes into
dataset.json, and its hash into every shard, so the hash changes with any setting that changes the data.
Settings added later stay out of it at their default (HASHED_IF_SET), so older datasets keep their bytes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from calibrated_kabsch import paths
from calibrated_kabsch.data.dataset import BODY_GENERATORS, HOLDS_MOTION, json_hash
from calibrated_kabsch.data.io import read_config
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.artefacts.base import (
    CONSISTENCY,
    SHARED_SLIDE,
    SHARED_SLIDE_LABEL,
    consistency_of,
    shared_slide,
    tissue_linked,
    with_consistency,
    with_tissue_link,
)
from calibrated_kabsch.sim.artefacts.registry import get_family, load_family_config, params_record, scaled
from calibrated_kabsch.sim.fitted_skin import FITTED_SKIN, FITTED_SKIN_LABEL, FittedSkin
from calibrated_kabsch.sim.motion_presets import CALIBRATION_HOLD_FLEXIONS_DEG, PRESETS, calibration_hold_phases
from calibrated_kabsch.sim.placement import PLACEMENT, PLACEMENT_LABEL, Placement, placement_from_dict
from calibrated_kabsch.sim.skin_cover import SKIN_COVER, SKIN_COVER_LABEL, SkinCover
from calibrated_kabsch.sim.skin_source import BONE_FIXED_LABEL, DEFAULT_SKIN_SOURCE, SKIN_SOURCES

DEFAULT_ARTEFACT_CONFIGS = 'configs/artefacts'
SIDES = ('right', 'left')
MIN_TATTOOS = 3  # per segment: a rigid fit needs three points
HASHED_IF_SET = {'hold_flexions_deg': CALIBRATION_HOLD_FLEXIONS_DEG}  # added later: out of to_dict at default


@dataclass(frozen=True)
class Split:
    """Default body split: n_test(n_bodies) test bodies, chosen with the seed (generate.body_split)."""

    test_fraction: float = 0.25
    seed: int = 0

    def __post_init__(self):
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError(f'split test_fraction {self.test_fraction}, expected 0 <= fraction < 1')

    def n_test(self, n_bodies: int) -> int:
        """round(test_fraction * n_bodies), Python's rounding (half to even)."""
        return int(round(self.test_fraction * n_bodies))


@dataclass(frozen=True)
class DatasetConfig:
    """A resolved dataset config (module docstring). params: family name -> its Params (sim/artefacts/)."""

    name: str
    label: str
    generator: str
    n_bodies: int
    motions: tuple[str, ...]
    mixes: tuple[tuple[str, ...], ...]
    params: dict = field(default_factory=dict)
    population_seed: int = 0
    betas_std: float = 1.0
    side: str = 'right'
    motion_seed: int = 0
    hold_flexions_deg: tuple[float, ...] = CALIBRATION_HOLD_FLEXIONS_DEG
    recording_seed: int = 0
    n_tattoos_per_segment: int = 8
    split: Split = Split()
    skin_source: str = DEFAULT_SKIN_SOURCE
    placement: Placement | None = None
    skin_cover: SkinCover | None = None
    fitted_skin: FittedSkin | None = None
    layout_from: str | None = None

    def __post_init__(self):
        problems = []
        if self.skin_source not in SKIN_SOURCES:
            problems.append(f'skin_source {self.skin_source!r}, expected one of {SKIN_SOURCES}')
        if self.skin_cover is not None and self.skin_source != DEFAULT_SKIN_SOURCE:
            problems.append(f'{SKIN_COVER} needs skin_source {DEFAULT_SKIN_SOURCE!r}')
        if self.fitted_skin is not None and self.skin_cover is None:
            problems.append(f'{FITTED_SKIN} needs {SKIN_COVER}: its larger slides would push the bone through the skin')
        if not self.name or any(c in self.name for c in '/\\') or self.name.startswith('.'):
            problems.append(f'name {self.name!r} must be a plain folder name')
        if 'synthetic' not in self.label.lower() or 'ASSUMED' not in self.label:
            problems.append("the label must say 'synthetic' and 'ASSUMED'")
        if self.generator not in BODY_GENERATORS:
            problems.append(f'generator {self.generator!r}, expected one of {BODY_GENERATORS}')
        if self.n_bodies < 1:
            problems.append(f'n_bodies {self.n_bodies}, expected at least 1')
        if self.side not in SIDES:
            problems.append(f'side {self.side!r}, expected one of {SIDES}')
        if not self.motions:
            problems.append('motions is empty: name at least one motion preset')
        for motion in self.motions:
            if motion == HOLDS_MOTION:
                problems.append(f'{HOLDS_MOTION} is not a motion here: every body gets its holds shard anyway')
            elif motion not in PRESETS:
                problems.append(f'motion {motion!r}, expected one of {sorted(set(PRESETS) - {HOLDS_MOTION})}')
        if len(set(self.motions)) != len(self.motions):
            problems.append(f'motions {list(self.motions)} name a motion twice')
        if not self.mixes or not all(self.mixes):
            problems.append('mixes must be a non-empty list of non-empty lists of family names')
        for mix in self.mixes:
            if len(set(mix)) != len(mix):
                problems.append(f'mix {list(mix)} names a family twice')
            for name in mix:
                if name not in self.params:
                    problems.append(f'mix {list(mix)}: no parameters for {name!r}')
                elif get_family(name).kind == 'holds':
                    problems.append(
                        f'{name} is a holds family: it acts on measured hold bone frames, not on tattoos; '
                        'generate does not apply it yet'
                    )
        try:
            calibration_hold_phases(self.hold_flexions_deg)
        except ValueError as error:
            problems.append(f'hold_flexions_deg: {error}')
        if len(set(self.hold_flexions_deg)) != len(self.hold_flexions_deg):
            problems.append(f'hold_flexions_deg {list(self.hold_flexions_deg)} names a flexion twice')
        if self.n_tattoos_per_segment < MIN_TATTOOS:
            problems.append(f'n_tattoos_per_segment {self.n_tattoos_per_segment}, expected at least {MIN_TATTOOS}')
        if self.betas_std <= 0:
            problems.append(f'betas_std {self.betas_std}, expected above 0')
        n_test = self.split.n_test(self.n_bodies)
        if self.split.test_fraction > 0 and not 0 < n_test < self.n_bodies:
            problems.append(
                f'split test_fraction {self.split.test_fraction} gives {n_test} of {self.n_bodies} bodies for '
                'testing; with a test split, both sides need a body (or set test_fraction 0)'
            )
        if problems:
            raise ValueError(f'dataset config {self.name!r}: ' + '; '.join(problems))

    def mix_of(self, body_index: int) -> tuple[str, ...]:
        """The artefact mix of body body_index (round robin over mixes)."""
        return self.mixes[body_index % len(self.mixes)]

    def shard_label(self, mix: tuple[str, ...]) -> str:
        """The label, plus TISSUE_LINK_LABEL when a family of the mix has its tissue link on, plus the population
        consistency of its families when above 0."""
        linked = with_tissue_link(self.label, any(tissue_linked(self.params[name]) for name in mix))
        label = with_consistency(linked, [consistency_of(self.params[name]) for name in mix])
        if self.skin_source == 'bone_fixed' and BONE_FIXED_LABEL not in label:
            label = f'{label}; {BONE_FIXED_LABEL}'
        if any(shared_slide(self.params[name]) for name in mix) and SHARED_SLIDE_LABEL not in label:
            label = f'{label}; {SHARED_SLIDE_LABEL}'
        if self.placement is not None and PLACEMENT_LABEL not in label:
            label = f'{label}; {PLACEMENT_LABEL}'
        if self.skin_cover is not None and SKIN_COVER_LABEL not in label:
            label = f'{label}; {SKIN_COVER_LABEL}'
        if self.fitted_skin is not None and FITTED_SKIN_LABEL not in label:
            label = f'{label}; {FITTED_SKIN_LABEL}'
        return label

    def to_dict(self) -> dict:
        """Every setting as plain JSON values, the family parameters included (dataset.json 'config')."""
        values = asdict(self)
        values['params'] = {name: params_record(self.params[name]) for name in sorted(self.params)}
        values['motions'] = list(self.motions)
        values['mixes'] = [list(mix) for mix in self.mixes]
        values['holds_motion'] = HOLDS_MOTION
        if values['skin_source'] == DEFAULT_SKIN_SOURCE:
            del values['skin_source']  # added later: out of to_dict at its default
        if self.placement is None:
            del values[PLACEMENT]  # added later: out of to_dict when absent
        else:
            values[PLACEMENT] = self.placement.to_dict()
        if self.skin_cover is None:
            del values[SKIN_COVER]  # added later: out of to_dict when absent
        if self.fitted_skin is None:
            del values[FITTED_SKIN]  # added later: out of to_dict when absent
        else:
            values[FITTED_SKIN] = self.fitted_skin.to_dict()
        if self.layout_from is None:
            del values['layout_from']  # added later: out of to_dict when absent
        for key, default in HASHED_IF_SET.items():
            if tuple(values[key]) == default:
                del values[key]
            else:
                values[key] = list(values[key])
        return values

    @property
    def config_hash(self) -> str:
        return json_hash(self.to_dict())


SCALES = {'skin_scale': 'skin', 'recording_scale': 'markers'}  # config key -> the family kind it scales
KEYS = {f.name for f in fields(DatasetConfig)} - {'params'} | {
    'artefact_configs',
    CONSISTENCY,
    SHARED_SLIDE,
    *SCALES,
}  # of a config file, 'extends' resolved


def family_params(names: set[str], folder: str | Path) -> dict:
    """name -> Params, from <folder>/<name>.json (registry.load_family_config checks the ASSUMED notes)."""
    folder = Path(folder)
    params = {}
    for name in sorted(names):
        path = folder / f'{name}.json'
        if not path.exists():
            get_family(name)  # an unknown name says so; a known one lacks its config file
            raise ValueError(f'{path}: no config for the artefact family {name!r}')
        loaded_name, params[name] = load_family_config(path)
        if loaded_name != name:
            raise ValueError(f'{path}: family {loaded_name!r}, expected {name!r}')
    return params


def with_population_consistency(params: dict, consistency: float) -> dict:
    """params with population_consistency set in every family that has one; refused if none has."""
    has = {name for name, p in params.items() if CONSISTENCY in {f.name for f in fields(p)}}
    if not has:
        raise ValueError(f'{CONSISTENCY} is set, but no family of the mixes has one')
    return {name: replace(p, **{CONSISTENCY: consistency}) if name in has else p for name, p in params.items()}


def with_scale(params: dict, key: str, factor: float) -> dict:
    """params with the amplitudes of every family of the key's kind (SCALES) times factor; refused if none has it."""
    if factor < 0:
        raise ValueError(f'{key} {factor}, expected 0 or more')
    kind = {name for name in params if get_family(name).kind == SCALES[key]}
    if not kind:
        raise ValueError(f'{key} is set, but no {SCALES[key]} family is in the mixes')
    return {name: scaled(name, p, factor) if name in kind else p for name, p in params.items()}


def with_shared_slide(params: dict) -> dict:
    """params with shared_slide on in every slide family; refused if no family of the mixes has the switch."""
    has = {name for name, p in params.items() if SHARED_SLIDE in {f.name for f in fields(p)}}
    if not has:
        raise ValueError(f'{SHARED_SLIDE} is set, but no slide family is in the mixes')
    return {name: replace(p, **{SHARED_SLIDE: True}) if name in has else p for name, p in params.items()}


def config_from_dict(values: dict) -> DatasetConfig:
    """The resolved DatasetConfig of a config file's values (module docstring)."""
    unknown = sorted(set(values) - KEYS)
    if unknown:
        raise ValueError(f'dataset config: unknown keys {unknown}, expected some of {sorted(KEYS)}')
    values = dict(values)
    motions, mixes = values.pop('motions', []), values.pop('mixes', [])
    if not isinstance(motions, list) or not (isinstance(mixes, list) and all(isinstance(m, list) for m in mixes)):
        raise ValueError('dataset config: motions must be a list of names, mixes a list of lists of names')
    if values.get(PLACEMENT) is not None:
        values[PLACEMENT] = placement_from_dict(values[PLACEMENT])
    if values.get(SKIN_COVER) is not None:
        values[SKIN_COVER] = SkinCover(**values[SKIN_COVER])
    if values.get(FITTED_SKIN) is not None:
        values[FITTED_SKIN] = FittedSkin(**values[FITTED_SKIN])
    if 'hold_flexions_deg' in values:
        values['hold_flexions_deg'] = tuple(float(f) for f in values['hold_flexions_deg'])
    folder = REPO / values.pop('artefact_configs', DEFAULT_ARTEFACT_CONFIGS)
    params = family_params({name for mix in mixes for name in mix}, folder)
    for key in SCALES:
        if key in values:
            params = with_scale(params, key, float(values.pop(key)))
    if values.pop(SHARED_SLIDE, False):
        params = with_shared_slide(params)
    if CONSISTENCY in values:
        consistency = float(values.pop(CONSISTENCY))
        params = with_population_consistency(params, consistency)
        values['label'] = with_consistency(values.get('label', ''), consistency)
    return DatasetConfig(
        motions=tuple(motions),
        mixes=tuple(tuple(mix) for mix in mixes),
        params=params,
        split=Split(**values.pop('split', {})),
        **values,
    )


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """The resolved DatasetConfig of configs/datasets/<name>.json."""
    path = Path(path)
    try:
        return config_from_dict(read_config(path))
    except (TypeError, ValueError) as error:
        raise ValueError(f'{path}: {error}') from error


def check_config_hash(folder: str | Path) -> str | None:
    """The config hash of configs/datasets/<name>.json, checked against the one the dataset was made with (its
    dataset.json); a mismatch is refused. None without a config file."""
    folder = Path(folder)
    path = paths.DATASET_CONFIGS / f'{folder.name}.json'
    if not path.exists():
        return None
    stored = json.loads((folder / 'dataset.json').read_text())['config_hash']
    resolved = load_dataset_config(path).config_hash
    if resolved != stored:
        raise ValueError(
            f'{folder}: config hash {stored[:12]} in dataset.json, but {path} resolves to {resolved[:12]}; '
            'regenerate the dataset or restore its config'
        )
    return resolved
