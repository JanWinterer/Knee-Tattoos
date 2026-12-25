"""Dataset shards: one npz per (body, motion, artefact mix, seed), and the manifest of a dataset folder.

A shard is a Trial plus the record of how it was made, stored as plain arrays and JSON strings, so that
np.load(allow_pickle=False) reads it. In memory a shard is the dict of those arrays (Shard). The arrays
are float64, so Trial -> shard -> Trial gives the same numbers bit for bit.

Keys (F frames, N tattoos; metres; frame numbers index the first axis of the truth arrays, as in Truth):

    format_version          ()          SHARD_FORMAT_VERSION
    trial                   JSON        name, side, fps, source, notes, calib_frames, landmarks, extras
    frames                  (F,)        frame numbers (the keys of Trial.markers)
    times_s                 (F,)        seconds per frame; absent when the trial has no times (frame / fps)
    marker_ids              (N,)        every id of the segment map or of the markers, sorted
    markers                 (F, N, 3)   tattoo centres, NaN where unseen
    marker_segment          (N,)        FEMUR, TIBIA, IGNORE; '' for a tracked id the segment map lacks
    marker_admissible       (N,)        incision flag of the segment map
    hold_frames             JSON        still frames of each calibration hold (Trial.calib_poses), or null
    calib_snapshot_ids      (K,)        calibration positions given directly (Trial.calib_snapshot),
    calib_snapshot          (K, 3)          both absent without them
    T_FT, B_F, B_T          (P, 4, 4)   truth: knee pose and bone frames, absent without truth
    knee_deg                (P,)        true flexion in degrees (truth only, if the trial has it)
    true_point_frames       (Fp,)       true tattoo centres (truth only, if the trial has them):
    true_point_ids          (Np,)           frames, ids and (Fp, Np, 3) positions, NaN where the
    true_points             (Fp, Np, 3)     trial has none
    motion_table            (F, C)      the motion table the trial was made with (sim/motion_table.py),
    motion_columns          (C,)            both absent without one
    body                    JSON        Body
    artefacts               JSON        list of Artefact (empty: no artefact)
    meta                    JSON        motion, seed, label, generator_version, config_hash, git_commit

A dataset folder holds dataset.json, manifest.csv (one row per shard) and shards/<file>.npz. Full meshes
stay out of shards: a viewer regenerates them from the body record. dataset.json and manifest.csv hold no
time, so generating a dataset twice gives the same bytes (sim/generate.py writes the time into its own log).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch import paths
from calibrated_kabsch.data import io
from calibrated_kabsch.data.trial import Trial, Truth

SHARD_FORMAT_VERSION = 1
DATASET_FORMAT_VERSION = 1
DATASET_JSON = 'dataset.json'
MANIFEST_CSV = 'manifest.csv'
SHARDS_DIR = 'shards'
MANIFEST_COLUMNS = ['file', 'body_id', 'generator', 'gender', 'motion', 'family', 'seed', 'n_frames', 'split_tags']
SHARD_COLUMNS = [c for c in MANIFEST_COLUMNS if c not in ('file', 'split_tags')]  # set by the shard
TEXT_COLUMNS = [c for c in MANIFEST_COLUMNS if c not in ('seed', 'n_frames')]  # read as str
BODY_GENERATORS = ('standin', 'skel')
SKEL_GENDERS = ('male', 'female')
ARTEFACT_LABEL = 'ASSUMED amplitudes, not measured'
NO_ARTEFACT = 'none'  # family of a shard without artefacts
HOLDS_MOTION = 'calibration_holds'  # motion of the one holds shard of every body
HIP_HOLDS_MOTION = 'hip_holds'  # more holds, and
HIP_MOTION = 'knee_hip'  # a motion, with the hip moved on its own: in datasets made for a correction that knows the hip
# Body.anthropometrics names (sim/anthropometrics.py measures them at pose 0). Metres.
ANTHROPOMETRICS = (
    'height_m',
    'thigh_length_m',  # hip centre to knee centre
    'shank_length_m',  # knee centre to ankle centre
    'thigh_girth_m',  # mid-thigh
    'calf_girth_m',  # largest
    'knee_width_m',
    'tissue_thickness_thigh_m',  # mean distance from the tattoo patch region to the bone surface
    'tissue_thickness_shank_m',
)

Shard = dict  # npz key -> array, or str for the JSON keys (see module docstring)


def _int_or_none(value) -> int | None:
    """Seeds as plain int (a numpy integer is not JSON), None stays None."""
    return None if value is None else int(value)


@dataclass
class Body:
    """One body: enough to regenerate its meshes, and the anthropometric features.

    generator: 'standin' or 'skel'. gender: 'male' or 'female' for SKEL, 'standin' for the stand-in.
    betas: SKEL shape coefficients in export order, empty for the stand-in. shape: stand-in shape
    parameters in metres (sim/standin.StandinShape), empty for SKEL. anthropometrics: metres, measured on
    the pose-0 mesh, names from ANTHROPOMETRICS; a measure that was not taken is absent.
    seed: the body seed (sim/population.py), None for a fixed body. It is the root of the body's shape and
    tissue streams, so every shard of the body, its holds shard included, carries this same record and
    the same tissue.
    """

    body_id: str
    generator: str
    gender: str
    betas: tuple[float, ...] = ()
    shape: dict[str, float] = field(default_factory=dict)
    anthropometrics: dict[str, float] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self):
        if self.generator not in BODY_GENERATORS:
            raise ValueError(f'body {self.body_id}: generator {self.generator!r}, expected one of {BODY_GENERATORS}')
        if self.generator == 'skel' and self.gender not in SKEL_GENDERS:
            raise ValueError(f'body {self.body_id}: SKEL gender {self.gender!r}, expected one of {SKEL_GENDERS}')
        if self.generator == 'standin' and self.gender != 'standin':
            raise ValueError(f"body {self.body_id}: stand-in gender {self.gender!r}, expected 'standin'")
        self.betas = tuple(float(b) for b in self.betas)  # plain floats: numpy float32 is not JSON
        self.shape = {key: float(value) for key, value in self.shape.items()}
        self.anthropometrics = {key: float(value) for key, value in self.anthropometrics.items()}
        unknown = sorted(set(self.anthropometrics) - set(ANTHROPOMETRICS))
        if unknown:
            raise ValueError(
                f'body {self.body_id}: unknown anthropometrics {unknown}, expected names from {ANTHROPOMETRICS}'
            )
        self.seed = _int_or_none(self.seed)


@dataclass
class Artefact:
    """One artefact family applied to the shard (sim/artefacts/). Every amplitude is ASSUMED."""

    family: str
    params: dict
    seed: int | None
    label: str = ARTEFACT_LABEL

    def __post_init__(self):
        self.seed = _int_or_none(self.seed)


@dataclass
class ShardInfo:
    """How a shard was made. label: the caveat every result from the shard keeps (e.g. 'synthetic')."""

    body: Body
    motion: str
    artefacts: list[Artefact]
    seed: int
    label: str
    generator_version: str = ''
    config_hash: str = ''
    git_commit: str | None = None

    def __post_init__(self):
        if not self.label.strip():
            raise ValueError('a shard needs a label (e.g. synthetic, ASSUMED STA amplitudes)')
        self.seed = int(self.seed)

    @property
    def family(self) -> str:
        """The artefact mix as one name: families joined by '+', NO_ARTEFACT without any."""
        return '+'.join(a.family for a in self.artefacts) or NO_ARTEFACT


def json_hash(value) -> str:
    """sha1 of value as JSON with sorted keys: equal values give equal hashes across runs."""
    return hashlib.sha1(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# --- points: {frame: {id: xyz}} <-> (frames, ids, (F, N, 3)) -------------------------------------------------


def points_array(points: dict, frames: list[int], ids: list[int]) -> np.ndarray:
    """(F, N, 3) float64 positions of {frame: {id: (3,)}} for these frames and ids, NaN where absent."""
    out = np.full((len(frames), len(ids), 3), np.nan)
    column = {marker_id: k for k, marker_id in enumerate(ids)}
    for i, frame in enumerate(frames):
        for marker_id, xyz in points[frame].items():
            out[i, column[marker_id]] = xyz
    return out


def points_dict(frames, ids, array: np.ndarray) -> dict[int, dict[int, np.ndarray]]:
    """Inverse of points_array: every frame is kept (maybe empty); a position is present where all three
    coordinates are finite."""
    array = np.array(array, dtype=float)  # a copy: the points never share memory with the input
    present = np.isfinite(array).all(axis=2)
    return {
        int(frame): {int(marker_id): array[i, k] for k, marker_id in enumerate(ids) if present[i, k]}
        for i, frame in enumerate(frames)
    }


def point_ids(points: dict) -> list[int]:
    """Sorted ids of {frame: {id: (3,)}}, over all frames."""
    return sorted({marker_id for pts in points.values() for marker_id in pts})


# --- Trial <-> shard ------------------------------------------------------------------------------------------


def shard_from_trial(trial: Trial, info: ShardInfo, motion_table: pd.DataFrame | None = None) -> Shard:
    """The shard arrays of a trial (module docstring). motion_table: one row per trial frame, numeric."""
    frames = trial.frames
    ids = sorted(set(trial.segment_map) | set(point_ids(trial.markers)))
    segment = [trial.segment_map.get(marker_id, ('', False)) for marker_id in ids]
    shard: Shard = {
        'format_version': np.array(SHARD_FORMAT_VERSION),
        'trial': json.dumps(
            {
                'name': trial.name,
                'side': trial.side,
                'fps': trial.fps,
                'source': trial.source,
                'notes': list(trial.notes),
                'calib_frames': [int(f) for f in trial.calib_frames],
                'landmarks': trial.landmarks,
                'extras': trial.extras,
            }
        ),
        'frames': np.array(frames, dtype=np.int64),
        'marker_ids': np.array(ids, dtype=np.int64),
        'markers': points_array(trial.markers, frames, ids),
        'marker_segment': np.array([name for name, _ in segment], dtype=str),
        'marker_admissible': np.array([admissible for _, admissible in segment], dtype=bool),
        'hold_frames': json.dumps(
            [[int(f) for f in hold] for hold in trial.calib_poses] if trial.calib_poses is not None else None
        ),
        'body': json.dumps(asdict(info.body)),
        'artefacts': json.dumps([asdict(a) for a in info.artefacts]),
        'meta': json.dumps(
            {
                'motion': info.motion,
                'seed': info.seed,
                'label': info.label,
                'generator_version': info.generator_version,
                'config_hash': info.config_hash,
                'git_commit': info.git_commit,
            }
        ),
    }
    if trial.times:  # {} means no times, as in Trial.time_s
        missing = sorted(set(frames) - set(trial.times))
        if missing:
            raise ValueError(f'trial {trial.name}: no time for frames {missing[:5]}')
        shard['times_s'] = np.array([trial.times[f] for f in frames], dtype=float)
    if trial.calib_snapshot is not None:
        snapshot_ids = sorted(trial.calib_snapshot)
        shard['calib_snapshot_ids'] = np.array(snapshot_ids, dtype=np.int64)
        shard['calib_snapshot'] = np.array([trial.calib_snapshot[m] for m in snapshot_ids], dtype=float).reshape(-1, 3)
    if trial.truth is not None:
        truth = trial.truth
        shard |= {key: np.array(getattr(truth, key), dtype=float) for key in ('T_FT', 'B_F', 'B_T')}
        if truth.knee_deg is not None:
            shard['knee_deg'] = np.array(truth.knee_deg, dtype=float)
        if truth.points is not None:
            point_frames, true_ids = sorted(truth.points), point_ids(truth.points)
            shard['true_point_frames'] = np.array(point_frames, dtype=np.int64)
            shard['true_point_ids'] = np.array(true_ids, dtype=np.int64)
            shard['true_points'] = points_array(truth.points, point_frames, true_ids)
    if motion_table is not None:
        if len(motion_table) != len(frames):
            raise ValueError(f'motion table has {len(motion_table)} rows, the trial {len(frames)} frames')
        shard['motion_table'] = motion_table.to_numpy(dtype=float)
        shard['motion_columns'] = np.array(list(motion_table.columns), dtype=str)
    return shard


def trial_from_shard(shard: Shard) -> Trial:
    """The Trial of a shard. A marker whose coordinates are not all finite comes back absent."""
    meta = json.loads(shard['trial'])
    frames = shard['frames']
    truth = None
    if 'T_FT' in shard:
        points = None
        if 'true_points' in shard:
            points = points_dict(shard['true_point_frames'], shard['true_point_ids'], shard['true_points'])
        truth = Truth(
            T_FT=np.array(shard['T_FT'], dtype=float),
            B_F=np.array(shard['B_F'], dtype=float),
            B_T=np.array(shard['B_T'], dtype=float),
            points=points,
            knee_deg=np.array(shard['knee_deg'], dtype=float) if 'knee_deg' in shard else None,
        )
    snapshot = None
    if 'calib_snapshot' in shard:
        snapshot = {
            int(m): np.array(xyz, dtype=float)
            for m, xyz in zip(shard['calib_snapshot_ids'], shard['calib_snapshot'], strict=True)
        }
    segment_map = {
        int(m): (str(name), bool(admissible))
        for m, name, admissible in zip(
            shard['marker_ids'], shard['marker_segment'], shard['marker_admissible'], strict=True
        )
        if name
    }
    times = None
    if 'times_s' in shard:
        times = {int(f): float(t) for f, t in zip(frames, shard['times_s'], strict=True)}
    return Trial(
        name=meta['name'],
        markers=points_dict(frames, shard['marker_ids'], shard['markers']),
        segment_map=segment_map,
        side=meta['side'],
        fps=meta['fps'],
        source=meta['source'],
        notes=meta['notes'],
        calib_frames=meta['calib_frames'],
        calib_snapshot=snapshot,
        truth=truth,
        landmarks=meta['landmarks'],
        times=times,
        extras=meta['extras'],
        calib_poses=json.loads(shard['hold_frames']),
    )


def shard_info(shard: Shard) -> ShardInfo:
    """The record of how the shard was made."""
    meta = json.loads(shard['meta'])
    body = json.loads(shard['body'])
    return ShardInfo(
        body=Body(**body),
        motion=meta['motion'],
        artefacts=[Artefact(**a) for a in json.loads(shard['artefacts'])],
        seed=meta['seed'],
        label=meta['label'],
        generator_version=meta['generator_version'],
        config_hash=meta['config_hash'],
        git_commit=meta['git_commit'],
    )


def motion_table_of(shard: Shard) -> pd.DataFrame | None:
    """The motion table (float64 columns), or None if the shard has none."""
    if 'motion_table' not in shard:
        return None
    return pd.DataFrame(shard['motion_table'], columns=[str(c) for c in shard['motion_columns']])


def shard_file_name(info: ShardInfo) -> str:
    """<body>__<motion>__<family>__seed<k>.npz: one file per (body, motion, artefact mix, seed)."""
    return f'{info.body.body_id}__{info.motion}__{info.family}__seed{info.seed}.npz'


def write_shard(shard: Shard, path: str | Path) -> Path:
    """Write the shard as a compressed npz. Returns the path. Written to a temporary file first, so an
    interrupted write never leaves a truncated shard under the final name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    with partial.open('wb') as file:  # an open file: np.savez would append .npz to a path without it
        np.savez_compressed(file, **shard)
    partial.replace(path)
    return path


def read_shard(path: str | Path) -> Shard:
    """Read a shard written by write_shard. Refuses another format version."""
    shard = io.load_npz(path)
    version = int(shard.get('format_version', -1))
    if version != SHARD_FORMAT_VERSION:
        raise ValueError(f'{path}: shard format {version}, this code reads format {SHARD_FORMAT_VERSION}')
    return shard


# --- manifest -------------------------------------------------------------------------------------------------


@dataclass
class Manifest:
    """dataset.json (name, generator version, config and its hash) and manifest.csv (shards)."""

    name: str
    generator_version: str
    config: dict
    shards: pd.DataFrame  # one row per shard, MANIFEST_COLUMNS; 'file' is the name inside shards/

    @property
    def config_hash(self) -> str:
        return json_hash(self.config)


def manifest_row(shard: Shard, file: str, split_tags: tuple[str, ...] = ()) -> dict:
    """The manifest.csv row of one shard. split_tags: free labels for the splits, joined by ';'."""
    info = shard_info(shard)
    return {
        'file': file,
        'body_id': info.body.body_id,
        'generator': info.body.generator,
        'gender': info.body.gender,
        'motion': info.motion,
        'family': info.family,
        'seed': int(info.seed),
        'n_frames': len(shard['frames']),
        'split_tags': ';'.join(split_tags),
    }


def write_manifest(manifest: Manifest, folder: str | Path) -> Path:
    """Write dataset.json and manifest.csv (rows sorted by file) into folder. Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        'format_version': DATASET_FORMAT_VERSION,
        'name': manifest.name,
        'generator_version': manifest.generator_version,
        'config': manifest.config,
        'config_hash': manifest.config_hash,
    }
    (folder / DATASET_JSON).write_text(json.dumps(meta, indent=1) + '\n')
    rows = manifest.shards[MANIFEST_COLUMNS].sort_values('file')  # KeyError if a column is missing
    rows.to_csv(folder / MANIFEST_CSV, index=False)
    return folder


def read_manifest(folder: str | Path) -> Manifest:
    """Read dataset.json and manifest.csv. Refuses another format version or other columns."""
    folder = Path(folder)
    meta = json.loads((folder / DATASET_JSON).read_text())
    if meta.get('format_version') != DATASET_FORMAT_VERSION:
        raise ValueError(f'{folder}: dataset format {meta.get("format_version")}, expected {DATASET_FORMAT_VERSION}')
    shards = pd.read_csv(folder / MANIFEST_CSV, dtype=dict.fromkeys(TEXT_COLUMNS, str), keep_default_na=False)
    if list(shards.columns) != MANIFEST_COLUMNS:
        raise ValueError(f'{folder / MANIFEST_CSV}: columns {list(shards.columns)}, expected {MANIFEST_COLUMNS}')
    return Manifest(meta['name'], meta['generator_version'], meta['config'], shards)


def find_dataset(name: str | Path) -> Path | None:
    """A dataset folder, or the folder of that name under paths.DATASETS; None if neither holds a dataset."""
    return next((f for f in (Path(name), paths.DATASETS / name) if (f / 'dataset.json').exists()), None)


def resolve_dataset(name: str | Path) -> Path:
    """find_dataset, refused when there is none."""
    folder = find_dataset(name)
    if folder is None:
        raise FileNotFoundError(
            f'no dataset {str(name)!r} (neither a dataset folder nor a name under {paths.DATASETS})'
        )
    return folder


def check_manifest(folder: str | Path) -> list[str]:
    """Problems of a dataset folder; empty when consistent. Checks the config hash, that every row names a
    distinct shard that exists and matches it (body, motion, family, seed, frame count), that every
    shard in shards/ is listed, that every body has exactly one holds shard (motion HOLDS_MOTION), and
    that all shards of one body_id carry the same body record (the holds shard of a body is linked to its
    motion shards by body_id)."""
    folder = Path(folder)
    manifest = read_manifest(folder)
    problems = []
    stored_hash = json.loads((folder / DATASET_JSON).read_text())['config_hash']
    if stored_hash != manifest.config_hash:
        problems.append(f'{DATASET_JSON}: config_hash {stored_hash} is not the hash of its config')
    files = manifest.shards['file'].tolist()
    problems += [f'{name}: listed {count} times' for name, count in sorted(Counter(files).items()) if count > 1]
    on_disk = {path.name for path in (folder / SHARDS_DIR).glob('*.npz')}
    problems += [f'{name}: in {SHARDS_DIR}/ but not in {MANIFEST_CSV}' for name in sorted(on_disk - set(files))]
    holds = manifest.shards.assign(is_holds=manifest.shards['motion'] == HOLDS_MOTION).groupby('body_id')['is_holds']
    problems += [
        f'body {body_id}: {count} holds shards ({HOLDS_MOTION}), expected 1'
        for body_id, count in holds.sum().items()
        if count != 1
    ]
    first_body: dict[str, tuple[str, Body]] = {}  # body_id -> (file, record) of its first shard
    for row in manifest.shards.to_dict('records'):
        if row['file'] not in on_disk:
            problems.append(f'{row["file"]}: in {MANIFEST_CSV} but not in {SHARDS_DIR}/')
            continue
        try:
            shard = read_shard(folder / SHARDS_DIR / row['file'])
            actual = manifest_row(shard, row['file'], ())
            body = shard_info(shard).body
        except (OSError, ValueError, KeyError) as error:  # unreadable, another format, or keys missing
            problems.append(f'{row["file"]}: cannot read: {error}')
            continue
        for column in SHARD_COLUMNS:
            if actual[column] != row[column]:
                problems.append(f'{row["file"]}: {column} is {row[column]!r} here, {actual[column]!r} in the shard')
        file, first = first_body.setdefault(body.body_id, (row['file'], body))
        if body != first:
            problems.append(f'{row["file"]}: body {body.body_id} has another record than in {file}')
    return problems
