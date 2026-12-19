"""The Calibration class and its json file.

For each segment, P0 holds the tattoo positions at the calibration pose and B0 the bone frame at that pose,
in the same coordinates. frame_source says where B0 came from: 'oracle' (ground truth, so simulation only,
and results are labelled TRACKING-ONLY) or 'landmarks' (pointer touches on the bone).

The estimator only calls reference(). A calibration whose B0 depends on the knee pose (multi_pose/) sets
depends_on_pose and answers reference(seg, knee_pose); this one gives the same B0 for every pose.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAME_SOURCES = ('oracle', 'landmarks')


@dataclass
class Calibration:
    P0: dict[str, dict[int, np.ndarray]]
    B0: dict[str, np.ndarray]
    frame_source: str
    side: str
    calib_frame: int
    method: str = 'oracle'

    @property
    def label(self) -> str:
        """Shown on every output. Oracle calibrations only measure tracking, not the whole method."""
        return 'TRACKING-ONLY (oracle calibration)' if self.frame_source == 'oracle' else 'END-TO-END'

    @property
    def depends_on_pose(self) -> bool:
        """False: B0 is the same for every knee pose, so the estimator needs a single pass."""
        return False

    def reference(self, seg: str, knee_pose: np.ndarray | None = None) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """(P0, B0) of one segment. This calibration is the same at every knee pose, so knee_pose is unused.

        knee_pose: (4, 4) the estimator's first-pass tibia-in-femur pose, for calibrations that depend on it.
        """
        return self.P0[seg], self.B0[seg]

    def describe(self, knee_pose: np.ndarray) -> dict:
        """Per-frame details for the results table; pose-dependent calibrations override it. None here."""
        return {}

    def describe_frame(self, result) -> dict:
        """Per-frame details from the estimator's second pass (result: its PoseResult). The estimator's only hook:
        core/estimate.py calls this, never describe. By default describe of the first-pass knee pose; a calibration
        that needs more of the frame (tattoos seen, residuals) overrides it."""
        return self.describe(result.T_FT_first_pass)

    def to_dict(self) -> dict:
        """The calibration as plain JSON-ready values (metres)."""
        return {
            'units': 'm',
            'method': self.method,
            'frame_source': self.frame_source,
            'side': self.side,
            'calib_frame': self.calib_frame,
            'P0': {seg: {str(mid): p.tolist() for mid, p in pts.items()} for seg, pts in self.P0.items()},
            'B0': {seg: B.tolist() for seg, B in self.B0.items()},
        }


def median_snapshot(markers: dict[int, dict[int, np.ndarray]], frames) -> dict[int, np.ndarray]:
    """Median position of each marker over the given still frames. Markers never seen are left out."""
    by_id: dict[int, list] = {}
    for f in frames:
        for mid, p in markers.get(f, {}).items():
            by_id.setdefault(mid, []).append(p)
    return {mid: np.median(np.asarray(ps), axis=0) for mid, ps in by_id.items()}


def save(calib: Calibration, path: str | Path) -> None:
    """Write the calibration as json (metres): calib.to_dict(), so a subclass adds its own parts."""
    Path(path).write_text(json.dumps(calib.to_dict(), indent=1) + '\n')


def load(path: str | Path) -> Calibration:
    """Read a single-pose calibration written by save(). Multi-pose files: multi_pose.load_multi_pose."""
    data = json.loads(Path(path).read_text())
    if 'multi_pose' in data:
        raise ValueError(
            f'{path} is a multi-pose calibration; read it with core.calibration.multi_pose.load_multi_pose.'
        )
    if data.get('frame_source') not in FRAME_SOURCES:
        raise ValueError(f"calibration needs frame_source in {FRAME_SOURCES}, got {data.get('frame_source')!r}")
    return Calibration(
        P0={seg: {int(mid): np.array(p) for mid, p in pts.items()} for seg, pts in data['P0'].items()},
        B0={seg: np.array(B) for seg, B in data['B0'].items()},
        frame_source=data['frame_source'],
        side=data['side'],
        calib_frame=int(data['calib_frame']),
        method=data.get('method', 'oracle'),
    )
