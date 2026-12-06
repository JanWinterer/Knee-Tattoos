"""The Calibration class and its json file.

For each segment, P0 holds the tattoo positions at the calibration pose and B0 the bone frame at that pose,
in the same coordinates. frame_source says where B0 came from: 'oracle' (ground truth, so simulation only,
and results are labelled TRACKING-ONLY) or 'landmarks' (pointer touches on the bone).

The estimator only calls reference(). A calibration that depends on flexion would override it.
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

    def reference(self, seg: str, flexion_deg: float | None = None) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """(P0, B0) of one segment. This calibration is the same at every flexion, so flexion_deg is unused."""
        return self.P0[seg], self.B0[seg]


def median_snapshot(markers: dict[int, dict[int, np.ndarray]], frames) -> dict[int, np.ndarray]:
    """Median position of each marker over the given still frames. Markers never seen are left out."""
    by_id: dict[int, list] = {}
    for f in frames:
        for mid, p in markers.get(f, {}).items():
            by_id.setdefault(mid, []).append(p)
    return {mid: np.median(np.asarray(ps), axis=0) for mid, ps in by_id.items()}


def save(calib: Calibration, path: str | Path) -> None:
    """Write the calibration as json (metres)."""
    data = {
        'units': 'm',
        'method': calib.method,
        'frame_source': calib.frame_source,
        'side': calib.side,
        'calib_frame': calib.calib_frame,
        'P0': {seg: {str(mid): p.tolist() for mid, p in pts.items()} for seg, pts in calib.P0.items()},
        'B0': {seg: B.tolist() for seg, B in calib.B0.items()},
    }
    Path(path).write_text(json.dumps(data, indent=1) + '\n')


def load(path: str | Path) -> Calibration:
    """Read a calibration written by save()."""
    data = json.loads(Path(path).read_text())
    if data.get('frame_source') not in FRAME_SOURCES:
        raise ValueError(f"calibration needs frame_source in {FRAME_SOURCES}, got {data.get('frame_source')!r}")
    return Calibration(
        P0={seg: {int(mid): np.array(p) for mid, p in pts.items()} for seg, pts in data['P0'].items()},
        B0={seg: np.array(B) for seg, B in data['B0'].items()},
        frame_source=data['frame_source'], side=data['side'], calib_frame=int(data['calib_frame']),
        method=data.get('method', 'oracle'))
