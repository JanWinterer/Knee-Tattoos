"""Gross outliers: a few tattoos far from where they really are, as after a wrong identification. The share of frames
and the distance are test settings of the caller, not measurements."""

from __future__ import annotations

import numpy as np

Markers = dict[int, dict[int, np.ndarray]]


def add_gross_outliers(
    markers: Markers,
    segment_map: dict,
    fraction: float,
    distance_mm: float,
    seed: int | np.random.Generator,
    skip_frames: list[int],
) -> tuple[Markers, set[tuple[int, int]]]:
    """In a fraction of the frames, move one or two tattoos per segment by distance_mm in a random direction.

    Args:
        markers: {frame: {id: (3,) metres}}.
        segment_map: id -> (segment, admissible).
        fraction: share of frames that get outliers (test setting).
        distance_mm: how far each chosen tattoo is moved (test setting).
        seed: random seed, or the generator to draw from.
        skip_frames: frames never touched, for example the calibration frames.

    Returns:
        (new markers dict, set of (frame, id) that were moved).
    """
    rng = np.random.default_rng(seed)
    candidates = [frame for frame in sorted(markers) if frame not in skip_frames]
    n_frames = int(round(fraction * len(candidates)))
    chosen_frames = sorted(rng.choice(candidates, size=n_frames, replace=False).tolist())
    out = {frame: dict(points) for frame, points in markers.items()}
    moved = set()
    for frame in chosen_frames:
        for segment in ('FEMUR', 'TIBIA'):
            ids = sorted(m for m in out[frame] if segment_map.get(m, ('IGNORE', False))[0] == segment)
            number = min(rng.integers(1, 3), len(ids))  # one or two tattoos, none if the segment has none
            for marker_id in rng.choice(ids, size=number, replace=False) if ids else ():
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)  # random unit vector
                out[frame][int(marker_id)] = out[frame][int(marker_id)] + direction * distance_mm / 1000.0
                moved.add((int(frame), int(marker_id)))
    return out, moved
