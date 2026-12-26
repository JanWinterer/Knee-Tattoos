"""A Recording from the saved shards of a dataset body, so the new path can be compared with the methods package."""

import numpy as np

from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration.recording import HoldRecord, Recording, Truth


def recording_of(holds, motion, hold_frames: list[list[int]], more=()) -> Recording:
    """holds, motion: Trials of one body. hold_frames: the frames of the holds used, the reference hold first. more:
    (Trial, frames) of holds from another shard. Bone poses are the simulator's."""
    used = [(holds, frames) for frames in hold_frames] + list(more)
    truth = lambda t, frames: {s: getattr(t.truth, f'B_{s[0]}')[frames] for s in SEGMENTS}  # noqa: E731
    records = [
        HoldRecord(
            f'hold {i}',
            tattoos=[t.markers.get(f, {}) for f in frames],
            bones={s: B[0] for s, B in truth(t, frames).items()},
        )
        for i, (t, frames) in enumerate(used)
    ]
    n = len(motion.truth.B_F)
    return Recording(
        name=motion.name,
        side=motion.side,
        segment_map=motion.segment_map,
        holds=records,
        tracking=[motion.markers.get(f, {}) for f in range(n)],
        times_s=np.arange(n) / motion.fps,
        label='dataset shard',
        truth=Truth(
            holds={s: np.stack([r.bones[s] for r in records]) for s in SEGMENTS}, tracking=truth(motion, slice(None))
        ),
    )
