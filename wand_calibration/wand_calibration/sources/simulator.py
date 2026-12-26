"""A simulated leg, posed and touched as the procedure says. Same bodies, skin, tattoos and camera noise as the datasets of
calibrated_kabsch, but at any pose: the leg is posed again for every new list of holds.

Source settings: body ('skel_000' or its number, 'standin_000' without the SKEL licence), skin ('original' or 'fitted'),
tattoos (a placement of PLACEMENTS), camera_noise. The wand is not a simulated tracker: its tip is known, and only the
errors named in the wand settings are added. The scan of the bones is exact: their meshes, with the chosen points marked.
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from zlib import crc32

import numpy as np
import pandas as pd

from calibrated_kabsch import paths
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import (
    HOLDS_MOTION,
    SHARDS_DIR,
    ShardInfo,
    find_dataset,
    read_manifest,
    read_shard,
)
from calibrated_kabsch.data.skel import bone_indices, true_bone_frames
from calibrated_kabsch.sim.artefacts.base import SkinMotion
from calibrated_kabsch.sim.artefacts.registry import apply_skin, get_family, make_artefact
from calibrated_kabsch.sim.body_view import body_index, bone_mesh, leg_mesh
from calibrated_kabsch.sim.dataset_config import DatasetConfig, load_dataset_config
from calibrated_kabsch.sim.fitted_skin import body_skin
from calibrated_kabsch.sim.generate import GENERATOR_VERSION, shard_seed
from calibrated_kabsch.sim.motion_presets import (
    CALIBRATION_HOLD_S,
    CALIBRATION_MOVE_S,
    PRESET_FPS,
    PRESETS,
    cosine_ease,
    empty_table,
    make_preset,
)
from calibrated_kabsch.sim.motion_table import validate_motion_table
from calibrated_kabsch.sim.population import measured, population_body
from calibrated_kabsch.sim.shards import body_layout, body_npz, layout_of_shard, layout_sites, shard_trial
from calibrated_kabsch.sim.skin_cover import SkinCoverError
from wand_calibration.points import Bone, BonePoint, choose
from wand_calibration.procedure import MIN_POINTS, POSE_COLUMNS, Pose, Procedure, ProcedureError
from wand_calibration.recording import HoldRecord, Recording, Scan, Touch, Truth
from wand_calibration.wand import OPEN_DEG, Contact, Reach, touch

SKINS = {'fitted': 'skel_pop32_fitted', 'original': 'skel_pop32_covered'}  # skin -> dataset name before the placement
PLACEMENTS = {'close': 'close', 'medium': 'c00', 'high': 'high', 'very high': 'very_high', 'spread': 'spread'}
STANDIN_CONFIG = 'standin_demo'
SETTINGS = {'body': 'skel_000', 'skin': 'fitted', 'tattoos': 'medium', 'camera_noise': True}
MOTIONS = tuple(name for name in PRESETS if name not in (HOLDS_MOTION, 'hip_holds'))
# In a dataset's label, but not true here: a run has its own holds and motion.
NOT_HERE = (', six calibration holds', ', screw_home_supine')
TRACKED = 'tracked poses'  # the motion name of a list of poses, for its noise seed


@dataclass
class Picture:
    """What the page draws, in the world of the leg (SKEL axes, metres). P: the frames of the holds with the moves between
    them, then the tracked ones.

    skin (P, V, 3), skin_faces, bones: segment -> Bone in its own frame, poses: segment -> (P, 4, 4), tattoos (P, N, 3),
    hold_frames: per hold its frames, first_tracked: index of the first tracked frame, contacts: per hold the touches.
    T_world_tracker: (4, 4) from the coordinates of the measurements.
    """

    skin: np.ndarray
    skin_faces: np.ndarray
    bones: dict[str, Bone]
    poses: dict[str, np.ndarray]
    tattoos: np.ndarray
    hold_frames: list[list[int]]
    first_tracked: int
    contacts: list[list[Contact]]
    T_world_tracker: np.ndarray


def settings_of(source: dict) -> dict:
    """The source settings with their defaults, checked."""
    given = {k: v for k, v in source.items() if k not in ('kind', 'folder')}
    unknown = sorted(set(given) - set(SETTINGS))
    if unknown:
        raise ProcedureError(
            f'simulator: unknown setting {", ".join(map(repr, unknown))}; known: {", ".join(SETTINGS)}'
        )
    out = {**SETTINGS, **given}
    if isinstance(out['body'], int):
        out['body'] = f'skel_{out["body"]:03d}'
    for key, known in (('skin', SKINS), ('tattoos', PLACEMENTS)):
        if out[key] not in known:
            raise ProcedureError(f'simulator {key} {out[key]!r}: expected one of {", ".join(known)}')
    return out


def dataset_config(settings: dict) -> DatasetConfig:
    """The dataset whose bodies, skin and tattoos are used."""
    if str(settings['body']).startswith('standin_'):
        name = STANDIN_CONFIG
    else:
        name = f'{SKINS[settings["skin"]]}_{PLACEMENTS[settings["tattoos"]]}'
    return load_dataset_config(paths.DATASET_CONFIGS / f'{name}.json')


def label_of(config: DatasetConfig) -> str:
    """What the dataset says about its bodies, skin and tattoos."""
    label = config.label
    for phrase in NOT_HERE:
        label = label.replace(phrase, '')
    return label


def path_table(
    poses: list[Pose] | tuple[Pose, ...], hold_s: float, move_s: float
) -> tuple[pd.DataFrame, list[list[int]]]:
    """The motion table through these poses, each held for hold_s, with smooth moves of move_s, and the frames of each hold.
    It starts in the rest pose, where every simulated motion starts: as part of the first hold, or one frame before."""
    n_hold, n_move = max(1, round(hold_s * PRESET_FPS)), max(1, round(move_s * PRESET_FPS))
    rest = np.zeros(len(POSE_COLUMNS))
    rows, holds, now = [], [], rest
    for index, pose in enumerate(poses):
        there = np.array(pose.values)
        if index or np.any(there):
            if not rows:
                rows.append(rest[None])
            rows.append(cosine_ease(now, there, np.arange(n_move)[:, None] / n_move))
        n = sum(map(len, rows))
        holds.append(list(range(n, n + n_hold)))
        rows.append(np.tile(there, (n_hold, 1)))
        now = there
    values = np.concatenate(rows)
    table = empty_table(len(values))
    table[list(POSE_COLUMNS.values())] = values
    return validate_motion_table(table), holds


def tracked_table(procedure: Procedure) -> tuple[pd.DataFrame, str]:
    """The table of the tracked motion and its name."""
    tracking = procedure.tracking
    if tracking.poses is not None:
        return path_table(tracking.poses, 1.0 / PRESET_FPS, tracking.seconds_per_move)[0], TRACKED
    if tracking.motion not in MOTIONS:
        raise ProcedureError(f'tracking motion {tracking.motion!r}: expected one of {", ".join(MOTIONS)}')
    return make_preset(tracking.motion, tracking.seed), tracking.motion


def _table_text(table: pd.DataFrame) -> str:
    return table.to_csv(index=False, float_format='%.10g')  # the precision a SKEL export is posed with


def _table_from(text: str) -> pd.DataFrame:
    return validate_motion_table(pd.read_csv(StringIO(text)))


def _layout(config: DatasetConfig, body_id: str, npz: dict):
    """The body's tattoo spots and camera: those of the saved dataset, or chosen here when the config places them simply."""
    if config.placement is None and config.layout_from is None:
        return body_layout(npz, config.n_tattoos_per_segment)
    folder = find_dataset(config.layout_from or config.name)
    if folder is None:
        raise ProcedureError(
            f'the tattoo spots of {body_id} come from the dataset {config.name}, which is not on this machine. Make it '
            f'with: python -m calibrated_kabsch generate --config configs/datasets/{config.name}.json'
        )
    rows = read_manifest(folder).shards
    mine = rows[(rows['body_id'] == body_id) & (rows['motion'] == HOLDS_MOTION)]
    return layout_of_shard(read_shard(folder / SHARDS_DIR / mine['file'].iloc[0]))


@lru_cache(maxsize=16)
def moved_leg(name: str, index: int, motion: str, text: str, holds: tuple[tuple[int, ...], ...], noise: bool):
    """(Trial, npz with the moved skin, layout) of one body of the dataset config `name`, moved by the table `text`, as
    generate.body_shards makes a shard. holds: the frames of each hold, empty for a tracked motion. Kept, so a change of
    the points or the wand needs no new posing."""
    config, table = load_dataset_config(paths.DATASET_CONFIGS / f'{name}.json'), _table_from(text)
    body = population_body(config.generator, config.population_seed, index, config.betas_std)
    with tempfile.TemporaryDirectory(prefix='wand_') as tmp:
        try:
            npz, export, table = body_npz(body, table, config.side, tmp)
        except RuntimeError as error:
            raise ProcedureError(f'the leg could not be posed: {error}') from error
    if config.generator == 'skel':
        body = measured(body, export)
    layout = _layout(config, body.body_id, npz)
    cover = body_skin(
        config.skin_cover, config.fitted_skin, npz, body.seed
    )  # from frame 0, the rest pose of any motion
    seed = shard_seed(config.recording_seed, body.seed, motion)
    mix = [name for name in config.mix_of(index) if noise or get_family(name).kind != 'markers']
    artefacts = [make_artefact(name, config.params[name], body.seed, seed) for name in mix]
    info = ShardInfo(
        body=body,
        motion=motion,
        artefacts=artefacts,
        seed=seed,
        label=config.shard_label(tuple(mix)),
        generator_version=GENERATOR_VERSION,
        config_hash=config.config_hash,
        git_commit=None,
    )
    moving = SkinMotion(cover.at_rest(npz) if cover else npz, table, config.side, PRESET_FPS, layout_sites(layout))
    try:
        skin = apply_skin(moving, artefacts, body.anthropometrics, cover)
    except SkinCoverError as error:
        what = 'a hold' if holds else 'the tracked motion'
        raise ProcedureError(
            f'{what} bends this leg so far that the bone leaves the skin; choose a smaller pose ({error})'
        ) from error
    return shard_trial(skin, layout, info, [list(h) for h in holds] or None), skin, layout


def touch_all(
    procedure: Procedure, chosen: dict[str, list[BonePoint]], bones: dict[str, Bone], poses: list[dict], leg: int
) -> tuple[list[list[Contact]], list[str]]:
    """Per hold the touches of the wand on the chosen points it can reach there; and warnings. poses: per hold segment ->
    (4, 4) bone pose in the world. leg: the number of the body, so that every leg is missed in its own way; for one leg a
    changed setting leaves the misses as they were."""
    contacts = []
    for k, (hold, pose) in enumerate(zip(procedure.holds, poses, strict=True)):
        reach, here = Reach(bones, pose, hold.knee), []
        for s in SEGMENTS:
            draw = lambda p: np.random.default_rng([procedure.wand.seed, leg, k, crc32(f'{s}/{p.name}'.encode())])  # noqa: B023, E731
            touches = [touch(procedure.wand, s, p, reach, draw(p)) for p in chosen[s]]
            missing = [p.name for p, contact in zip(chosen[s], touches, strict=True) if contact is None]
            if len(touches) - len(missing) < MIN_POINTS:
                raise ProcedureError(
                    f'{hold.name}, {s.lower()}: the wand reaches only {len(touches) - len(missing)} of the chosen points, '
                    f'at least {MIN_POINTS} are needed. Out of reach: {", ".join(missing)}. The joint surfaces are open '
                    f'only from about {OPEN_DEG:g}° of knee bend; add points on the front or the sides'
                )
            here += [contact for contact in touches if contact is not None]
        contacts.append(here)
    warnings = []
    blocked = [
        f'{c.point} ({h.name})' for h, here in zip(procedure.holds, contacts, strict=True) for c in here if c.blocked
    ]
    if blocked:
        warnings.append(f'the wand passes through bone at {len(blocked)} touches, for example {blocked[0]}')
    reached = {(c.bone, c.point) for here in contacts for c in here}
    never = [p.name for s in SEGMENTS for p in chosen[s] if (s, p.name) not in reached]
    if never:
        warnings.append(f'out of reach at every hold: {", ".join(never)}')
    return contacts, warnings


def record(procedure: Procedure) -> Recording:
    """Pose the leg at every hold and through the tracked motion, touch the points, and write down what a real session
    would give: the touched points and the tattoos."""
    settings = settings_of(procedure.source)
    config = dataset_config(settings)
    body_id = str(settings['body'])
    prefix, _, digits = body_id.rpartition('_')
    if prefix != config.generator or not digits.isdigit() or int(digits) >= config.n_bodies:
        raise ProcedureError(
            f'simulator body {body_id!r}: expected {config.generator}_000 to _{config.n_bodies - 1:03d}'
        )
    index, noise = body_index(body_id), bool(settings['camera_noise'])
    hold_table, hold_frames = path_table(procedure.holds, CALIBRATION_HOLD_S, CALIBRATION_MOVE_S)
    track_table, motion = tracked_table(procedure)
    wanted = [
        (config.name, index, HOLDS_MOTION, _table_text(hold_table), tuple(map(tuple, hold_frames)), noise),
        (config.name, index, motion, _table_text(track_table), (), noise),
    ]
    with ThreadPoolExecutor(2) as pool:  # each SKEL posing is a process of its own
        parts = list(pool.map(lambda leg: moved_leg(*leg), wanted))
    return _recording(procedure, config, body_id, parts, hold_frames)


def _recording(procedure: Procedure, config, body_id: str, parts, hold_frames) -> Recording:
    (hold_trial, hold_skin, layout), (track_trial, _, _) = parts
    side, T_world = config.side, layout.T_world_cam
    truth = {s: getattr(hold_trial.truth, f'B_{s[0]}') for s in SEGMENTS}  # tracker coordinates
    at_hold = [{s: truth[s][frames[0]] for s in SEGMENTS} for frames in hold_frames]
    bones = {}
    for s, i, rest in zip(SEGMENTS, bone_indices(side), true_bone_frames(hold_skin, side), strict=True):
        bones[s] = Bone.from_mesh(s, *bone_mesh(hold_skin, i, rest[0]), side)
    chosen = {s: choose(bones[s], procedure.points.get(s.lower())) for s in SEGMENTS}
    contacts, warnings = touch_all(
        procedure, chosen, bones, [{s: T_world @ B for s, B in at.items()} for at in at_hold], body_index(body_id)
    )
    to_tracker = inv_T(T_world)
    holds = [
        HoldRecord(
            name=pose.name,
            touches=[Touch(c.bone, c.point, apply_T(to_tracker, c.measured), 'virtual wand') for c in here],
            tattoos=[dict(hold_trial.markers.get(f, {})) for f in frames],
        )
        for pose, here, frames in zip(procedure.holds, contacts, hold_frames, strict=True)
    ]
    reference = {s: {p.name: apply_T(at_hold[0][s], p.xyz) for p in chosen[s]} for s in SEGMENTS}
    scans = {s: Scan({p.name: p.xyz for p in chosen[s]}, bones[s].corners) for s in SEGMENTS}
    picture = _picture(layout, bones, parts, hold_frames, contacts, side)
    for pose in procedure.holds:
        if pose.untested:
            warnings.append(f'{pose.name}: {", ".join(pose.untested)} beyond the range the simulated leg was tested in')
    return Recording(
        name=body_id,
        side=side,
        segment_map=dict(hold_trial.segment_map),
        holds=holds,
        tracking=[dict(track_trial.markers.get(f, {})) for f in range(len(track_trial.truth.B_F))],
        times_s=np.arange(len(track_trial.truth.B_F)) / PRESET_FPS,
        label=label_of(config),
        notes=list(hold_trial.notes),
        warnings=warnings,
        truth=Truth(
            holds={s: np.stack([at[s] for at in at_hold]) for s in SEGMENTS},
            tracking={s: getattr(track_trial.truth, f'B_{s[0]}') for s in SEGMENTS},
            reference_points=reference,
        ),
        scans=scans if procedure.frames == 'scan' else {},
        picture=picture,
    )


def _picture(layout, bones, parts, hold_frames, contacts, side: str) -> Picture:
    keep, faces = leg_mesh(parts[0][1], side)
    verts = [np.asarray(skin['skin_verts'], dtype=float) for _, skin, _ in parts]
    frames = [true_bone_frames(skin, side) for _, skin, _ in parts]
    return Picture(
        skin=np.concatenate([v[:, keep] for v in verts]).astype(np.float32),
        skin_faces=faces,
        bones=bones,
        poses={s: np.concatenate([f[i] for f in frames]) for i, s in enumerate(SEGMENTS)},
        tattoos=np.concatenate([layout.points(v) for v in verts]),
        hold_frames=hold_frames,
        first_tracked=len(verts[0]),
        contacts=contacts,
        T_world_tracker=layout.T_world_cam,
    )


def bodies(generator: str = 'skel') -> list[str]:
    """The bodies a procedure can name."""
    config = dataset_config({**SETTINGS, 'body': f'{generator}_000'})
    return [f'{generator}_{i:03d}' for i in range(config.n_bodies)]
