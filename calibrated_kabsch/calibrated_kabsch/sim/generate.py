"""Generate a dataset folder from a dataset config: `python -m calibrated_kabsch generate --config <json>`.

Per body (one task of a process pool): its record (sim/population.population_body; a SKEL body is measured on
its holds export), the holds shard (motion calibration_holds, with calib_poses) and one shard per motion of the
config, all with the body's artefact mix (dataset_config.DatasetConfig.mix_of) and the same tattoos
(shards.body_layout). Seeds (tissue seed rule): skin families take the body seed, recording
families the shard seed, shard_seed(recording_seed, body seed, motion), so every shard has its own noise.

The folder (dataset.json, manifest.csv, shards/) depends only on the config and the code: generating twice
gives the same bytes, whatever the number of workers. Each worker runs numpy (and torch, for SKEL exports)
on one thread (parallel.py).
generate.json, the log, holds what differs between runs: the time, the wall time, workers, git state.
Workers are spawned, so a script that calls generate() needs the `if __name__ == '__main__':` guard (the
command line has it); without it every worker fails at start and the pool keeps replacing them.

Manifest split tags (for the experiments, which then need no new data): 'body:train' or 'body:test' from the config's
body split (body_split, seeded), and 'family:<name>' for every family of the shard's mix.

With a placement (sim/placement.py), every motion of a body is exported before its layout is chosen (the
camera check covers every frame), and layout/<body_id>.npz records the layout (strict_layout.layout_record).
With layout_from, the layout is the one of the same body in that dataset.
With skin_cover (sim/skin_cover.py), the layout is still chosen on the skin before the repair, so a dataset and its
repaired version have their tattoos on the same skin spots. The same holds for the second skin model (sim/fitted_skin.py).
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch import parallel
from calibrated_kabsch.data.dataset import (
    DATASET_JSON,
    HOLDS_MOTION,
    SHARDS_DIR,
    Manifest,
    ShardInfo,
    check_manifest,
    manifest_row,
    read_manifest,
    read_shard,
    resolve_dataset,
    shard_file_name,
    write_manifest,
    write_shard,
)
from calibrated_kabsch.sim.artefacts.registry import make_artefact
from calibrated_kabsch.sim.dataset_config import DatasetConfig, Split
from calibrated_kabsch.sim.fitted_skin import body_skin
from calibrated_kabsch.sim.motion_presets import PRESET_FPS, calibration_hold_frames, calibration_holds, make_preset
from calibrated_kabsch.sim.population import derived_seed, measured, population_body
from calibrated_kabsch.sim.shards import (
    BodyLayout,
    body_layout,
    body_npz,
    layout_of_shard,
    layout_sites,
    make_shard,
    strict_body_layout,
)
from calibrated_kabsch.sim.skin_source import body_rest, bone_fixed_npz
from calibrated_kabsch.sim.strict_layout import layout_record

GENERATOR_VERSION = 'generate 1.0'
GENERATE_JSON = 'generate.json'
LAYOUT_DIR = 'layout'  # strict placement only: layout/<body_id>.npz (strict_layout.layout_record)
logger = logging.getLogger(__name__)


def shard_seed(recording_seed: int, body_seed: int, motion: str) -> int:
    """The seed of one shard's recording noise: an int below 2**32, distinct per body and motion."""
    return derived_seed(recording_seed, body_seed, zlib.crc32(motion.encode()))


def body_split(n_bodies: int, split: Split) -> list[str]:
    """'train' or 'test' per body index: split.n_test(n_bodies) test bodies, drawn with split.seed."""
    test = set(np.random.default_rng(split.seed).permutation(n_bodies)[: split.n_test(n_bodies)].tolist())
    return ['test' if index in test else 'train' for index in range(n_bodies)]


def split_tags(split: str, mix: tuple[str, ...]) -> tuple[str, ...]:
    return (f'body:{split}', *(f'family:{name}' for name in mix))


def motion_table(config: DatasetConfig, motion: str) -> tuple[pd.DataFrame, list[list[int]] | None]:
    """The table of one motion and the frames of each of its holds: the holds motion at the config's
    hold_flexions_deg, a motion preset otherwise (no holds: None)."""
    if motion == HOLDS_MOTION:
        flexions = config.hold_flexions_deg
        return calibration_holds(PRESET_FPS, flexions_deg=flexions), calibration_hold_frames(PRESET_FPS, flexions)
    return make_preset(motion, config.motion_seed), None


def moved_body(config: DatasetConfig, body, folder: str) -> Iterator[tuple]:
    """(motion, 6-DOF npz, export, table, hold frames) per motion of the body, the holds first, one at a time."""
    for motion in (HOLDS_MOTION, *config.motions):
        table, hold_frames = motion_table(config, motion)
        npz, export, table = body_npz(body, table, config.side, folder)
        yield motion, npz, export, table, hold_frames


def layout_elsewhere(config: DatasetConfig, body_id: str) -> BodyLayout:
    """The layout of this body in the dataset config.layout_from (from its holds shard)."""
    folder = resolve_dataset(config.layout_from)
    rows = read_manifest(folder).shards
    mine = rows[(rows['body_id'] == body_id) & (rows['motion'] == HOLDS_MOTION)]
    if len(mine) != 1:
        raise ValueError(f'{folder}: {len(mine)} holds shards of {body_id}, expected 1 (layout_from)')
    return layout_of_shard(read_shard(folder / SHARDS_DIR / mine['file'].iloc[0]))


@dataclass(frozen=True)
class BodyTask:
    """What a worker needs to write the shards of one body."""

    config: DatasetConfig
    index: int
    split: str
    folder: Path  # the dataset folder being written
    git_commit: str | None


def body_shards(task: BodyTask) -> list[dict]:
    """Write the holds shard and the motion shards of one body into task.folder/shards/. Returns their rows."""
    config = task.config
    body = population_body(config.generator, config.population_seed, task.index, config.betas_std)
    mix = config.mix_of(task.index)
    rows = []
    with tempfile.TemporaryDirectory(prefix=f'{body.body_id}_') as tmp:
        layout = rest = cover = None
        moved = moved_body(config, body, tmp)
        if config.layout_from is not None:
            layout = layout_elsewhere(config, body.body_id)
        elif config.placement is not None:  # the strict layout checks every frame of every motion: all first
            moved = list(moved)
            layout, segments = strict_body_layout([m[1] for m in moved], config.placement, config.n_tattoos_per_segment)
            (task.folder / LAYOUT_DIR).mkdir(exist_ok=True)
            record = layout_record(segments, moved[0][1], config.placement, body.body_id)
            np.savez_compressed(task.folder / LAYOUT_DIR / f'{body.body_id}.npz', **record)
        for motion, npz, export, table, hold_frames in moved:  # holds first: its frame 0 is the body's rest pose
            if motion == HOLDS_MOTION:
                if body.generator == 'skel':
                    body = measured(body, export)
                if layout is None:
                    layout = body_layout(npz, config.n_tattoos_per_segment)
                if config.skin_source == 'bone_fixed':
                    rest = body_rest(npz, layout_sites(layout))
                cover = body_skin(config.skin_cover, config.fitted_skin, npz, body.seed)
            if rest is not None:
                npz = bone_fixed_npz(npz, rest)
            if cover is not None:
                npz = cover.at_rest(npz)
            seed = shard_seed(config.recording_seed, body.seed, motion)
            info = ShardInfo(
                body=body,
                motion=motion,
                artefacts=[make_artefact(name, config.params[name], body.seed, seed) for name in mix],
                seed=seed,
                label=config.shard_label(mix),
                generator_version=GENERATOR_VERSION,
                config_hash=config.config_hash,
                git_commit=task.git_commit,
            )
            shard = make_shard(npz, table, layout, info, hold_frames, cover)
            file = shard_file_name(info)
            write_shard(shard, task.folder / SHARDS_DIR / file)
            rows.append(manifest_row(shard, file, split_tags(task.split, mix)))
    return rows


def write_shards(config: DatasetConfig, folder: Path, workers: int, git_commit: str | None) -> list[dict]:
    """Write every shard and the manifest into folder, check it, and return the manifest rows."""
    (folder / SHARDS_DIR).mkdir()
    splits = body_split(config.n_bodies, config.split)
    tasks = [BodyTask(config, index, splits[index], folder, git_commit) for index in range(config.n_bodies)]
    rows = run_tasks(tasks, workers)
    write_manifest(Manifest(config.name, GENERATOR_VERSION, config.to_dict(), pd.DataFrame(rows)), folder)
    problems = check_manifest(folder)
    if problems:
        raise RuntimeError(f'{folder}: the new dataset fails check_manifest: ' + '; '.join(problems[:10]))
    return rows


def run_tasks(tasks: list[BodyTask], workers: int) -> list[dict]:
    """The manifest rows of every task, from a pool of single-threaded spawned workers."""
    rows = []
    for done, body_rows in enumerate(parallel.map_unordered(body_shards, tasks, workers), start=1):
        rows += body_rows
        logger.info('%d/%d bodies done', done, len(tasks))
    return rows


def default_workers(generator: str) -> int:
    """Pool size: one per core, at most 8; at most 2 for SKEL, whose exports each peak at about 3.5 GB of
    memory (exam motion, 160 frames, measured with /usr/bin/time -l)."""
    return parallel.default_workers(2 if generator == 'skel' else 8)


def generate(
    config: DatasetConfig,
    out: str | Path,
    workers: int | None = None,
    overwrite: bool = False,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> Path:
    """Write the dataset folder out (module docstring) and check it with check_manifest.

    The shards are written into a new hidden folder beside out (.<name>.<random>.partial), which replaces out
    only when every shard is written and the check passes; it is removed if generation fails. An existing out
    is replaced only with overwrite, and only if it is a dataset folder. No other folder is touched.

    Returns:
        The folder.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f'{out} exists; pass overwrite (--overwrite) to replace it')
        if not (out / DATASET_JSON).exists():
            raise FileExistsError(f'{out} exists and is not a dataset folder (no {DATASET_JSON}); not replacing it')
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f'.{out.name}.', suffix='.partial', dir=out.parent))  # ours alone
    partial.chmod(0o755)  # mkdtemp makes it owner-only
    try:
        workers = workers or default_workers(config.generator)
        start = time.perf_counter()
        rows = write_shards(config, partial, workers, git_commit)
        shard_bytes = sum(path.stat().st_size for path in (partial / SHARDS_DIR).glob('*.npz'))
        log = {
            'created': datetime.now().astimezone().isoformat(timespec='seconds'),
            'wall_s': round(time.perf_counter() - start, 2),
            'workers': workers,
            'n_bodies': config.n_bodies,
            'n_shards': len(rows),
            'shard_bytes': shard_bytes,
            'generator_version': GENERATOR_VERSION,
            'git_commit': git_commit,
            'git_dirty': git_dirty,
        }
        (partial / GENERATE_JSON).write_text(json.dumps(log, indent=1) + '\n')
    except BaseException:
        shutil.rmtree(partial)
        raise
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    logger.info('%s: %d shards, %.1f MB, %.1f s', out, len(rows), shard_bytes / 1e6, log['wall_s'])
    return out
