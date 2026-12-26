"""The anatomical landmarks a surgeon touches in an opened knee, and where each is on a bone mesh.

Only the knee end of each bone is open, so nothing here is far from the joint: the hip centre and the ankles, which robots
without a scan find through the skin, are not needed (frames.py). The README names the source of every landmark, and the
ones left out because a straight probe does not reach them while femur and tibia touch: the back of the condyles, the
lateral joint surface of the tibia and the foot of the posterior cruciate ligament.

Bone frame as in points.py. The rules work on any mesh: on a coarse one a condition that no vertex meets is skipped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.knee_angles import side_sign


class Places:
    """The vertices of a bone as seen by the rules, in mm: out (away from the body's midline), front, up, and the unit
    normals. centre: out of the middle between the two sides of the knee end."""

    def __init__(self, verts: np.ndarray, normals: np.ndarray, side: str, bone: str):
        s = side_sign(side)
        self.out, self.front, self.up = 1000.0 * verts[:, 0] * s, 1000.0 * verts[:, 1], 1000.0 * verts[:, 2]
        self.faces_front, self.faces_up = normals[:, 1], normals[:, 2]
        self.knee_end = self.between(-40, 35) if bone == 'FEMUR' else self.between(-45, 40)
        self.inner, self.outer = self.most(-self.out, self.knee_end), self.most(self.out, self.knee_end)
        self.centre = (self.out[self.inner] + self.out[self.outer]) / 2.0

    def between(self, low: float, high: float) -> np.ndarray:
        """Which vertices lie at this height; on a mesh too coarse to have any there, those of the nearest height."""
        miss = np.maximum(low - self.up, self.up - high)
        return miss <= max(0.0, miss.min() + 1.0 if miss.min() > 0 else 0.0)

    def most(self, score: np.ndarray, *conditions: np.ndarray) -> int:
        """The vertex with the highest score among those that meet the conditions."""
        keep = np.ones(len(self.up), dtype=bool)
        for condition in conditions:
            keep = keep & condition if (keep & condition).any() else keep
        return int(np.flatnonzero(keep)[np.argmax(score[keep])])


def _notch(p: Places) -> int:
    return p.most(-p.up, np.abs(p.out - p.centre) < 6, p.up < 20)


def _groove(p: Places) -> int:
    """In the middle, half way up the joint surface the kneecap glides in."""
    aim = p.up[_notch(p)] + 22
    middle = np.abs(p.out - p.centre)
    return p.most(-np.abs(p.up - aim) - middle, p.faces_front > 0.3, middle < 6)


def _condyle(p: Places, side: int) -> int:
    return p.most(-p.up, p.knee_end, side * (p.out - p.centre) > 8)


def _plateau(p: Places) -> tuple[np.ndarray, float, float]:
    """(which vertices are on top of the tibia, the middle from front to back, its depth)."""
    top = p.knee_end & (p.faces_up > 0.7)
    if not top.any():  # a tube without a lid
        top = p.up > p.up.max() - 1.0
    front = p.front[top]
    return top, (front.max() + front.min()) / 2.0, front.max() - front.min()


def _tibial_centre(p: Places) -> int:
    top, middle, _ = _plateau(p)
    return p.most(-np.hypot(p.out - p.centre, p.front - middle), top)


def _medial_plateau(p: Places) -> int:
    top, middle, depth = _plateau(p)
    width = p.out[p.outer] - p.out[p.inner]
    place = np.abs(p.centre - p.out - 0.25 * width) < 0.11 * width
    return p.most(-p.up, top, place, np.abs(p.front - middle) < 0.25 * depth)


@dataclass(frozen=True)
class Landmark:
    """use: what surgeons use it for, one or two short sentences for the page. find: the vertex on a mesh. joint: on a joint
    surface, so it is open only when the knee is bent."""

    name: str
    use: str
    find: Callable[[Places], int]
    joint: bool = False


# per bone; the first N_DEFAULT are touched by default: spread around the knee and open at every knee angle
N_DEFAULT = 4
LANDMARKS: dict[str, tuple[Landmark, ...]] = {
    'FEMUR': (
        Landmark(
            'medial epicondyle',
            'Inner end of the epicondylar axis, about which the knee bends. Robots put their control mark here.',
            lambda p: p.inner,
        ),
        Landmark('lateral epicondyle', 'Outer end of the epicondylar axis.', lambda p: p.outer),
        Landmark(
            'trochlear groove',
            'Deepest line of the kneecap groove: the front end of Whiteside’s line, which sets the turn of the implant.',
            _groove,
        ),
        Landmark(
            'anterior cortex',
            'Front of the shaft just above the joint. Sets the size of the femoral implant.',
            lambda p: p.most(p.front, p.between(50, 70)),
        ),
        Landmark(
            'femoral knee centre',
            'Top of the notch between the condyles. The long axis of the femur starts here.',
            _notch,
            joint=True,
        ),
        Landmark(
            'medial distal condyle',
            'Lowest point of the inner condyle. Sets how much bone is cut.',
            lambda p: _condyle(p, -1),
            joint=True,
        ),
        Landmark(
            'lateral distal condyle',
            'Lowest point of the outer condyle. Sets how much bone is cut.',
            lambda p: _condyle(p, 1),
            joint=True,
        ),
    ),
    'TIBIA': (
        Landmark(
            'tibial tubercle',
            'Where the patellar tendon ends. Its inner border is the front end of the Akagi line, the turn of the implant.',
            lambda p: p.most(p.front, p.between(-80, -50)),
        ),
        Landmark(
            "Gerdy's tubercle",
            'Bump on the front outer side, where the iliotibial band ends. Proposed as a guide for the tibial cut.',
            lambda p: p.most(0.75 * (p.out - p.centre) + 0.66 * p.front, p.between(-52, -34)),
        ),
        Landmark(
            'medial plateau edge',
            'Inner border of the plateau. The line between both borders is one guide for the turn of the implant.',
            lambda p: p.inner,
        ),
        Landmark(
            'medial metaphysis',
            'Flat inner face of the bone below the joint. Robots put pins or their control mark here.',
            lambda p: p.most(0.7 * (p.centre - p.out) + 0.5 * p.front, p.between(-65, -52)),
        ),
        Landmark('lateral plateau edge', 'Outer border of the plateau, the other end of that line.', lambda p: p.outer),
        Landmark(
            'tibial knee centre',
            'Middle of the plateau, just behind the anterior cruciate ligament. The long axis of the tibia starts here.',
            _tibial_centre,
            joint=True,
        ),
        Landmark(
            'medial plateau',
            'Lowest point of the inner joint surface. Sets how much bone is cut.',
            _medial_plateau,
            joint=True,
        ),
    ),
}


def get(bone: str, name: str) -> Landmark:
    return next(x for x in LANDMARKS[bone] if x.name == name)


def names(bone: str) -> list[str]:
    """The landmarks a procedure may name on a bone."""
    return [landmark.name for landmark in LANDMARKS[bone]]


def find(bone: str, name: str, verts: np.ndarray, normals: np.ndarray, side: str) -> int:
    """The vertex of a landmark. verts (V, 3) m and outward normals (V, 3) in the bone frame."""
    return get(bone, name).find(Places(verts, normals, side, bone))
