"""A leg from tables of measurements: files, or rows given directly. Works without any simulator, as for a real leg.

Source settings:

    "source": {
      "kind": "files", "side": "right",
      "touches": {"file": "touches.csv"},
      "tattoos": {"file": "tattoos.csv", "units": "mm", "columns": {"id": "marker", "x": "pos_x"}, "transform": [[...]]},
      "bone_of_tattoo": {"1": "femur", "2": "tibia"},
      "hold_times": {"rows": [{"hold": "straight", "from": 0, "to": 4.5}]}
    }

Tables (one row per point; metres unless units says otherwise):
    touches      hold, bone, point, x, y, z                 the points touched on the bones
    tattoos      hold, frame, id, bone, x, y, z             hold empty: a tracked frame, after the calibration
    bone_poses   hold, bone, pose                           a measured bone pose, 16 numbers row by row; instead of touches
    scan         bone, point, x, y, z                       the same points as marked on the scanned bone, in its frame
    truth        hold or frame, bone, pose                  optional: where the bones really were, only for the error
    hold_times   hold, from, to                             optional: then a time column can stand for the hold

Each table is one entry or a list of entries (points from several systems). An entry has file (.csv, .tsv, .json, .npz) or
rows, and optionally: columns (our name -> the name in the file), units ('m', 'cm', 'mm'), transform (4x4, from the file's
coordinates into the common ones, in metres) and source (a label for its points). The first hold is the reference hold.

"scan_surface": [{"bone": "femur", "file": "femur.stl", "units": "mm"}, ...] adds the surface of the scanned bones (binary
STL, mm unless units says otherwise), in the frame of the scan table. The bone frame of a scan: X to the subject's right, Y to
the front, Z up the bone, origin at the knee centre. Without a scan set frames to 'landmarks'.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.rigid_transforms import apply_T
from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration.procedure import BONES, Procedure, ProcedureError
from wand_calibration.recording import HoldRecord, Recording, Scan, Touch, Truth
from wand_calibration.surface import read_stl, write_stl

UNITS = {'m': 1.0, 'cm': 0.01, 'mm': 0.001}
TABLES = {
    'touches': ('bone', 'point', 'x', 'y', 'z'),
    'tattoos': ('id', 'x', 'y', 'z'),
    'bone_poses': ('hold', 'bone', 'pose'),
    'scan': ('bone', 'point', 'x', 'y', 'z'),
    'truth': ('bone', 'pose'),
    'hold_times': ('hold', 'from', 'to'),
}
SETTINGS = {'kind', 'folder', 'side', 'label', 'fps', 'bone_of_tattoo', 'scan_surface', *TABLES}
ENTRY = {'file', 'rows', 'columns', 'units', 'transform', 'source'}
FPS = 30.0  # frames per second of a recording that has no times and names no fps
DIGITS = 7  # decimals of the numbers written, in metres: finer than any tracker


def read_rows(entry: dict, folder: Path, where: str) -> pd.DataFrame:
    """The raw table of one entry: its rows, or its file by extension."""
    if ('file' in entry) == ('rows' in entry):
        raise ProcedureError(f"{where}: give either 'file' or 'rows'")
    if 'rows' in entry:
        rows = entry['rows']
        return rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = folder / entry['file']
    if not path.is_file():
        raise ProcedureError(f'{where}: no file {path}')
    kind = path.suffix.lower()
    if kind in ('.csv', '.tsv', '.txt'):
        return pd.read_csv(path, sep=None if kind == '.txt' else ',' if kind == '.csv' else '\t', engine='python')
    if kind == '.json':
        return pd.DataFrame(json.loads(path.read_text()))
    if kind == '.npz':
        with np.load(path, allow_pickle=False) as arrays:
            return pd.DataFrame({k: list(v) if v.ndim > 1 else v for k, v in arrays.items()})
    raise ProcedureError(f'{where}: {path.name}: expected .csv, .tsv, .json or .npz')


def as_pose(value, where: str) -> np.ndarray:
    """(4, 4) from 16 numbers: nested, flat, or as text separated by spaces."""
    try:
        numbers = np.array(value.split() if isinstance(value, str) else value, dtype=float).reshape(4, 4)
    except (ValueError, AttributeError) as error:
        raise ProcedureError(f'{where}: a pose is 16 numbers, row by row') from error
    R = numbers[:3, :3]
    if not (np.allclose(R @ R.T, np.eye(3), atol=1e-3) and np.linalg.det(R) > 0):
        raise ProcedureError(f'{where}: a pose needs a rotation in its first three rows and columns')
    return numbers


def read_entry(entry: dict, name: str, folder: Path) -> pd.DataFrame:
    """One entry as a table with our column names, in metres and in the common coordinates."""
    if not isinstance(entry, dict) or set(entry) - ENTRY:
        raise ProcedureError(f'{name}: expected settings among {", ".join(sorted(ENTRY))}, got {entry!r}')
    table = read_rows(entry, folder, name)
    table = table.rename(columns={theirs: ours for ours, theirs in entry.get('columns', {}).items()})
    missing = [c for c in TABLES[name] if c not in table.columns]
    if missing:
        raise ProcedureError(
            f'{name}: no column {", ".join(missing)} (found: {", ".join(map(str, table.columns))}). '
            "Name them in 'columns', our name first"
        )
    units = entry.get('units', 'm')
    if units not in UNITS:
        raise ProcedureError(f'{name}: units {units!r}, expected one of {", ".join(UNITS)}')
    T = as_pose(entry['transform'], f'{name} transform') if 'transform' in entry else np.eye(4)
    if 'x' in table.columns:
        xyz = table[['x', 'y', 'z']].to_numpy(dtype=float) * UNITS[units]
        table[['x', 'y', 'z']] = apply_T(T, xyz)
    if 'pose' in table.columns:
        poses = [as_pose(p, f'{name} row {i + 1}') for i, p in enumerate(table['pose'])]
        for pose in poses:
            pose[:3, 3] *= UNITS[units]
        table['pose'] = [T @ pose for pose in poses]
    if 'source' not in table.columns:
        table['source'] = entry.get('source') or entry.get('file') or 'rows'
    return table


def read_table(source: dict, name: str, folder: Path) -> pd.DataFrame | None:
    """Every entry of one table, one below the other; None when the source has none."""
    entries = source.get(name)
    if entries is None:
        return None
    table = pd.concat(
        [read_entry(e, name, folder) for e in (entries if isinstance(entries, list) else [entries])], ignore_index=True
    )
    if 'bone' in table.columns:
        bones = table['bone'].astype(str).str.lower()
        unknown = sorted(set(bones) - set(BONES))
        if unknown:
            raise ProcedureError(f'{name}: unknown bone {", ".join(map(repr, unknown))}; known: femur, tibia')
        table['bone'] = bones.map(BONES)
    return table


def name_holds(table: pd.DataFrame, times: pd.DataFrame | None, name: str) -> pd.DataFrame:
    """The table with a hold name per row ('' for none): its own hold column, or the span its time falls in."""
    if 'hold' in table.columns:
        hold = [('' if pd.isna(h) else f'{h:g}' if isinstance(h, float) else str(h)).strip() for h in table['hold']]
    elif times is not None and 'time' in table.columns:
        t = table['time'].to_numpy(dtype=float)
        hold = np.full(len(t), '', dtype=object)
        for row in times.to_dict('records'):
            hold[(t >= row['from']) & (t <= row['to'])] = str(row['hold'])
    elif name == 'tattoos':
        hold = ''
    else:
        raise ProcedureError(f'{name}: needs a hold column, or a time column and the table hold_times')
    return table.assign(hold=hold)


def frames_of(rows: pd.DataFrame) -> list[dict[int, np.ndarray]]:
    """The tattoos per frame: {id: (3,)} for each value of frame (or time), in order; one frame without either."""
    key = 'frame' if 'frame' in rows.columns else 'time' if 'time' in rows.columns else None
    groups = [g for _, g in rows.groupby(key, sort=True)] if key else [rows]
    return [
        {
            int(i): p
            for i, p in zip(g['id'], g[['x', 'y', 'z']].to_numpy(dtype=float), strict=True)
            if np.isfinite(p).all()
        }
        for g in groups
    ]


def record(procedure: Procedure) -> Recording:
    source = procedure.source
    unknown = sorted(set(source) - SETTINGS)
    if unknown:
        raise ProcedureError(
            f'files: unknown setting {", ".join(map(repr, unknown))}; known: {", ".join(sorted(SETTINGS))}'
        )
    if source.get('side') not in ('right', 'left'):
        raise ProcedureError("files: side must be 'right' or 'left'")
    folder = Path(source.get('folder', '.'))
    tables = {name: read_table(source, name, folder) for name in TABLES}
    if tables['tattoos'] is None or (tables['touches'] is None and tables['bone_poses'] is None):
        raise ProcedureError('files: needs the table tattoos, and touches or bone_poses')
    times = tables['hold_times']
    for name in ('touches', 'tattoos', 'bone_poses', 'truth'):
        if tables[name] is not None:
            tables[name] = name_holds(tables[name], times, name)
    touches, tattoos, poses = tables['touches'], tables['tattoos'], tables['bone_poses']
    order = list(dict.fromkeys([h for t in (touches, poses) if t is not None for h in t['hold'] if h]))
    if times is not None:
        order.sort(key=[str(h) for h in times['hold']].index)
    holds = [
        HoldRecord(
            name=name,
            touches=[
                Touch(r['bone'], str(r['point']), np.array([r['x'], r['y'], r['z']]), str(r['source']))
                for r in (touches[touches['hold'] == name].to_dict('records') if touches is not None else [])
            ],
            tattoos=frames_of(tattoos[tattoos['hold'] == name]) if (tattoos['hold'] == name).any() else [],
            bones={r['bone']: r['pose'] for r in poses[poses['hold'] == name].to_dict('records')}
            if poses is not None
            else {},
        )
        for name in order
    ]
    tracked = tattoos[tattoos['hold'] == '']
    if not len(tracked):
        raise ProcedureError('tattoos: no tracked frames; leave hold empty for the frames after the calibration')
    tracking = frames_of(tracked)
    if 'time' in tracked.columns:
        key = 'frame' if 'frame' in tracked.columns else 'time'
        times_s = tracked.groupby(key, sort=True)['time'].first().to_numpy(dtype=float)
    else:
        times_s = np.arange(len(tracking)) / float(source.get('fps', FPS))
    return Recording(
        name=procedure.name,
        side=source['side'],
        segment_map=_segment_map(source, tattoos),
        holds=holds,
        tracking=tracking,
        times_s=times_s,
        label=str(source.get('label', 'measurements from files; nothing here checks how they were made')),
        truth=_truth(tables['truth'], order, tracked, len(tracking)) if tables['truth'] is not None else None,
        scans=_scans(tables['scan'], source.get('scan_surface', []), folder) if procedure.frames == 'scan' else {},
    )


def _scans(marks: pd.DataFrame | None, surfaces: list[dict], folder: Path) -> dict[str, Scan]:
    """segment -> its marked places and, where there is a file, its surface."""
    corners = {}
    for i, entry in enumerate(surfaces):
        where = f'scan_surface {i + 1}'
        if not isinstance(entry, dict) or set(entry) - {'bone', 'file', 'units'} or not {'bone', 'file'} <= set(entry):
            raise ProcedureError(f'{where}: expected a bone, a file and optionally units, got {entry!r}')
        if entry['bone'] not in BONES or entry.get('units', 'mm') not in UNITS:
            raise ProcedureError(f'{where}: expected the bone femur or tibia, and units among {", ".join(UNITS)}')
        try:
            corners[BONES[entry['bone']]] = read_stl(folder / entry['file'], UNITS[entry.get('units', 'mm')])
        except (OSError, ValueError) as error:
            raise ProcedureError(f'{where}: {error}') from error
    out = {}
    for s in SEGMENTS if marks is not None else ():
        mine = marks[marks['bone'] == s]
        if len(mine):
            places = dict(zip(mine['point'].astype(str), mine[['x', 'y', 'z']].to_numpy(dtype=float), strict=True))
            out[s] = Scan(places, corners.get(s))
    return out


def _segment_map(source: dict, tattoos: pd.DataFrame) -> dict:
    """Which bone each tattoo is on: the setting bone_of_tattoo, or the table's bone column."""
    named = source.get('bone_of_tattoo') or (
        {i: s.lower() for i, s in zip(tattoos['id'], tattoos['bone'], strict=True)} if 'bone' in tattoos.columns else {}
    )
    out = {int(i): (BONES.get(str(bone).lower()), True) for i, bone in named.items()}
    if not out or None in {bone for bone, _ in out.values()}:
        raise ProcedureError("files: say which bone each tattoo is on: a column 'bone' in tattoos, or bone_of_tattoo")
    return out


def _truth(table: pd.DataFrame, order: list[str], tracked: pd.DataFrame, n_frames: int) -> Truth:
    """The true poses per hold and per tracked frame (rows without a hold): matched by frame number where both tables have
    one, in their order otherwise."""
    out = {'holds': {}, 'tracking': {}}
    for s in SEGMENTS:
        mine = table[table['bone'] == s]
        at = {r['hold']: r['pose'] for r in mine.to_dict('records') if r['hold']}
        free = mine[mine['hold'] == '']
        if 'frame' in free.columns and 'frame' in tracked.columns:  # a frame without any tattoo is only in the truth
            free = free[free['frame'].isin(tracked['frame'])].sort_values('frame', kind='stable')
        if set(order) - set(at) or len(free) != n_frames:
            raise ProcedureError(
                f'truth of the {s.lower()}: expected a pose for every hold and each of the {n_frames} tracked frames'
            )
        out['holds'][s] = np.stack([at[h] for h in order])
        out['tracking'][s] = np.stack(list(free['pose']))
    return Truth(**out)


def tables_of(recording: Recording) -> dict[str, list[dict]]:
    """A recording as rows of the tables above; record() reads them back. The truth goes along when there is one."""
    names = [h.name for h in recording.holds]
    names = [n if names.count(n) == 1 else f'{n} ({k + 1})' for k, n in enumerate(names)]  # two holds at the same pose
    xyz = lambda p: {axis: round(float(v), DIGITS) for axis, v in zip('xyz', p, strict=True)}  # noqa: E731
    out = {'touches': [], 'tattoos': [], 'bone_poses': [], 'scan': [], 'truth': []}
    for s, scan in recording.scans.items():
        out['scan'] += [{'bone': s.lower(), 'point': name, **xyz(p)} for name, p in scan.points.items()]
    frame = 0
    for name, hold in zip(names, recording.holds, strict=True):
        out['touches'] += [
            {'hold': name, 'bone': t.bone.lower(), 'point': t.point, **xyz(t.xyz), 'source': t.source}
            for t in hold.touches
        ]
        out['bone_poses'] += [{'hold': name, 'bone': s.lower(), 'pose': _text(T)} for s, T in hold.bones.items()]
        for seen in hold.tattoos:
            out['tattoos'] += [_tattoo(recording, name, frame, i, p) for i, p in seen.items()]
            frame += 1
    start = frame
    for k, seen in enumerate(recording.tracking):
        out['tattoos'] += [_tattoo(recording, '', start + k, i, p) for i, p in seen.items()]
    if recording.truth is not None:
        for s in SEGMENTS:
            out['truth'] += [
                {'hold': n, 'frame': -1, 'bone': s.lower(), 'pose': _text(T)}
                for n, T in zip(names, recording.truth.holds[s], strict=True)
            ]
            out['truth'] += [
                {'hold': '', 'frame': start + k, 'bone': s.lower(), 'pose': _text(T)}
                for k, T in enumerate(recording.truth.tracking[s])
            ]
    return {name: rows for name, rows in out.items() if rows}


def _text(T: np.ndarray) -> str:
    return ' '.join(f'{v:.9g}' for v in np.asarray(T, dtype=float).ravel())


def _tattoo(recording: Recording, hold: str, frame: int, marker: int, p: np.ndarray) -> dict:
    bone = recording.segment_map[marker][0].lower()
    x, y, z = (round(float(v), DIGITS) for v in p)
    return {'hold': hold, 'frame': frame, 'id': int(marker), 'bone': bone, 'x': x, 'y': y, 'z': z}


def write(procedure: Procedure, recording: Recording, folder: str | Path, kind: str = 'csv') -> Path:
    """The recording as files (kind: csv, tsv, json or npz) and a procedure.json that reads them: the form a real session
    would have. Returns the procedure.json."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source = {'kind': 'files', 'side': recording.side, 'label': recording.label}
    for name, rows in tables_of(recording).items():
        file, table = f'{name}.{kind}', pd.DataFrame(rows)
        if kind in ('csv', 'tsv'):
            table.to_csv(folder / file, index=False, sep=',' if kind == 'csv' else '\t')
        elif kind == 'json':
            (folder / file).write_text(json.dumps(rows, indent=1))
        elif kind == 'npz':
            np.savez(folder / file, **{c: np.array(table[c].tolist()) for c in table.columns})
        else:
            raise ProcedureError(f'cannot write {kind!r}: expected csv, tsv, json or npz')
        source[name] = {'file': file}
    for s, scan in recording.scans.items():
        if scan.surface is not None:
            write_stl(folder / f'{s.lower()}.stl', scan.surface)
            source.setdefault('scan_surface', []).append({'bone': s.lower(), 'file': f'{s.lower()}.stl'})
    values = replace(procedure, source=source).to_dict()
    kept = {k: values[k] for k in ('name', 'note', 'source', 'frames', 'correction', 'checks')}
    (folder / 'procedure.json').write_text(json.dumps(kept, indent=2) + '\n')
    return folder / 'procedure.json'
