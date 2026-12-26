"""The settings of one procedure: what is held, what is touched, how, and what is tracked. One JSON file, one dataclass.

Everything has a default, so {} is a complete procedure: the first simulated body, held at knee 0, 30 and 90 deg, four
landmarks per bone, an exact wand. An unknown key is an error that names the known ones.

    {
      "name": "my leg",
      "source": {"kind": "simulator", "body": "skel_000", "skin": "fitted", "tattoos": "medium", "camera_noise": true},
      "holds": [{}, {"knee": 30}, {"knee": 90, "hip": 45, "varus": 2}],
      "points": {"femur": 4, "tibia": ["tibial tubercle", "Gerdy's tubercle", {"name": "mine", "at_mm": [30, 5, -40]}, 6]},
      "wand": {"tilt_deg": 30, "turn_deg": 90, "miss_mm": 0, "tip_mm": 0},
      "correction": {"angles": "auto", "method": "auto"},
      "tracking": {"motion": "random"}
    }

A hold is a pose of the leg. The first one is the reference hold, where the tattoos are tied to the bones. Angles in deg,
shifts in mm, clinical signs as in calibrated_kabsch.core.knee_angles.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

BONES = {'femur': 'FEMUR', 'tibia': 'TIBIA'}  # name in the settings -> segment name in calibrated_kabsch
HIP_PER_KNEE = 0.5  # hip of a hold that names none: the heel slides on the table, as in the exam motion
MIN_POINTS = 3
# Angle or shift of a pose -> its column in the motion table, and the range the simulated motions stay in.
POSE_COLUMNS = {
    'knee': 'flexion_deg',
    'varus': 'varus_deg',
    'rotation': 'ie_deg',
    'lateral_mm': 'ml_mm',
    'anterior_mm': 'ap_mm',
    'distraction_mm': 'pd_mm',
    'hip': 'hip_flex_deg',
    'hip_side': 'hip_add_deg',
    'hip_rotation': 'hip_rot_deg',
}
TESTED_RANGE = {
    'knee': (0, 110),
    'varus': (-5, 5),
    'rotation': (-10, 10),
    'lateral_mm': (-3, 3),
    'anterior_mm': (-5, 5),
    'distraction_mm': (-2, 2),
    'hip': (0, 90),
    'hip_side': (-5, 5),
    'hip_rotation': (-5, 5),
}
ANGLES = tuple(POSE_COLUMNS)


class ProcedureError(ValueError):
    """Settings or measurements that cannot give a calibration; the message says what to change."""


def from_dict(cls, values: dict, where: str):
    """cls(**values), with an error that names the place and the known keys."""
    if not isinstance(values, dict):
        raise ProcedureError(f'{where}: expected settings in braces, got {values!r}')
    known = [f.name for f in fields(cls)]
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ProcedureError(f'{where}: unknown setting {", ".join(map(repr, unknown))}; known: {", ".join(known)}')
    return cls(**values)


def number(value, where: str, low: float = -float('inf'), high: float = float('inf')) -> float:
    """value as a float in [low, high]."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        span = '' if low == -float('inf') else f' from {low:g}' + ('' if high == float('inf') else f' to {high:g}')
        raise ProcedureError(f'{where}: expected a number{span}, got {value!r}')
    return float(value)


@dataclass(frozen=True)
class Pose:
    """One pose of the leg, away from the straight rest pose. hip None: it follows the knee (HIP_PER_KNEE)."""

    knee: float = 0.0
    varus: float = 0.0
    rotation: float = 0.0
    lateral_mm: float = 0.0
    anterior_mm: float = 0.0
    distraction_mm: float = 0.0
    hip: float | None = None
    hip_side: float = 0.0
    hip_rotation: float = 0.0
    name: str = ''

    def __post_init__(self):
        for angle in ANGLES:
            value = getattr(self, angle)
            if angle == 'hip' and value is None:
                value = HIP_PER_KNEE * number(self.knee, 'knee of a hold')
            object.__setattr__(self, angle, number(value, f'{angle} of a hold', -180, 180))
        if not self.name:
            object.__setattr__(self, 'name', self.describe())

    def describe(self) -> str:
        """'knee 90, hip 45, varus 2': the knee, and every other value that is not what it would be by default."""
        parts = [f'knee {self.knee:g}°']
        if self.hip != HIP_PER_KNEE * self.knee:
            parts.append(f'hip {self.hip:g}°')
        for angle in ANGLES:
            value = getattr(self, angle)
            if angle not in ('knee', 'hip') and value:
                name, unit = (angle[:-3], ' mm') if angle.endswith('_mm') else (angle.replace('_', ' '), '°')
                parts.append(f'{name} {value:g}{unit}')
        return ', '.join(parts)

    @property
    def values(self) -> tuple[float, ...]:
        """The nine values in the order of ANGLES."""
        return tuple(getattr(self, angle) for angle in ANGLES)

    @property
    def untested(self) -> list[str]:
        """The values outside the range the simulated motions stay in."""
        return [a for a in ANGLES if not TESTED_RANGE[a][0] <= getattr(self, a) <= TESTED_RANGE[a][1]]


def as_pose(value, where: str) -> Pose:
    """A pose from its settings; a bare number is a knee angle."""
    if isinstance(value, Pose):
        return value
    return from_dict(Pose, {'knee': value} if isinstance(value, int | float) else value, where)


@dataclass(frozen=True)
class Wand:
    """How the points are touched.

    tilt_deg: angle between the wand and the bone surface's outward direction; None: straight in, tilted only as far as
        needed to stay clear of the bones. turn_deg: the direction it tilts to, around that outward direction, 0 = up
        the leg. hand_deg: sd of the wand's angle from touch to touch, as a hand would vary it.
    miss_mm: how far the tip rests beside the point, sd per direction along the bone (the hand, not the tracker). tip_mm: error of the known tip
        position along the wand. Both 0: an exact wand, and then no angle changes the result.
    per_point: 'femur/medial epicondyle' -> its own tilt_deg and turn_deg.
    """

    tilt_deg: float | None = None
    turn_deg: float = 0.0
    hand_deg: float = 8.0
    miss_mm: float = 0.0
    tip_mm: float = 0.0
    per_point: dict = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self):
        if self.tilt_deg is not None:
            number(self.tilt_deg, 'wand tilt_deg', 0, 85)
        number(self.turn_deg, 'wand turn_deg', -360, 360)
        number(self.hand_deg, 'wand hand_deg', 0, 45)
        number(self.miss_mm, 'wand miss_mm', 0, 50)
        number(self.tip_mm, 'wand tip_mm', -50, 50)
        for key, own in self.per_point.items():
            bone, _, point = key.partition('/')
            if bone not in BONES or not point or not isinstance(own, dict) or set(own) - {'tilt_deg', 'turn_deg'}:
                raise ProcedureError(f"wand per_point {key!r}: expected 'femur/<point>' with tilt_deg and turn_deg")
            replace(self, per_point={}, **own)  # checks the numbers

    def angles_of(self, bone: str, point: str) -> tuple[float | None, float]:
        """(tilt, turn) for one point."""
        own = self.per_point.get(f'{bone.lower()}/{point}', {})
        return own.get('tilt_deg', self.tilt_deg), own.get('turn_deg', self.turn_deg)


@dataclass(frozen=True)
class Correction:
    """angles: what the skin error may depend on: names of ANGLES, or 'auto' (the knee, and the hip when the holds vary
    it on its own). method: 'through holds' (correction.ThroughHolds, any holds), 'surface' (core.correction.hip.HoldSurface,
    knee and hip, two to five holds that differ enough) or 'auto', the surface where it fits and 'through holds' elsewhere."""

    angles: str | tuple[str, ...] = 'auto'
    method: str = 'auto'

    def __post_init__(self):
        if self.angles != 'auto':
            names = (self.angles,) if isinstance(self.angles, str) else tuple(self.angles)
            if not names or set(names) - set(ANGLES) or len(set(names)) != len(names):
                raise ProcedureError(f"correction angles {self.angles!r}: expected 'auto' or some of {list(ANGLES)}")
            object.__setattr__(self, 'angles', names)
        if self.method not in ('auto', 'through holds', 'surface'):
            raise ProcedureError(f"correction method {self.method!r}: expected 'auto', 'through holds' or 'surface'")


@dataclass(frozen=True)
class Tracking:
    """The motion tracked after the calibration: a motion of the simulator by name, or a list of poses moved through, with
    seconds_per_move from one to the next. seed: of the random motion."""

    motion: str = 'random'
    seed: int = 0
    poses: tuple[Pose, ...] | None = None
    seconds_per_move: float = 1.5

    def __post_init__(self):
        number(self.seconds_per_move, 'tracking seconds_per_move', 0.1, 60)
        if self.poses is not None:
            poses = tuple(as_pose(p, f'tracking pose {i + 1}') for i, p in enumerate(self.poses))
            if not poses:
                raise ProcedureError('tracking poses: name at least one pose, or leave them out for a motion')
            object.__setattr__(self, 'poses', poses)


@dataclass(frozen=True)
class Checks:
    """When a measurement is refused or warned about.

    fit_mm: rms distance between the points of a hold and their places on the bone, after the paired fit; more: refused.
    turn_deg: angle between the touched bone and the one the tattoos show; more: refused, a point was swapped.
    still_mm: how far the tattoos may drift during a hold before a warning.
    """

    fit_mm: float = 8.0
    turn_deg: float = 35.0
    still_mm: float = 3.0


@dataclass(frozen=True)
class Procedure:
    """One procedure. points: bone -> how many points, or a list of landmarks, own points and a number of points spread over
    the bone (points.choose). frames: 'scan' (the bones are known from a scan, which is laid onto the touches) or 'landmarks'
    (no scan: axes from the landmarks touched at the reference hold); see frames.py."""

    name: str = 'default'
    note: str = ''
    source: dict = field(default_factory=lambda: {'kind': 'simulator'})
    holds: tuple[Pose, ...] = (Pose(), Pose(knee=30.0), Pose(knee=90.0))
    points: dict = field(default_factory=dict)
    wand: Wand = Wand()
    frames: str = 'scan'
    correction: Correction = Correction()
    tracking: Tracking = Tracking()
    checks: Checks = Checks()

    def __post_init__(self):
        for key, cls in (('wand', Wand), ('correction', Correction), ('tracking', Tracking), ('checks', Checks)):
            if not isinstance(getattr(self, key), cls):
                object.__setattr__(self, key, from_dict(cls, getattr(self, key), key))
        if not isinstance(self.source, dict) or not isinstance(self.points, dict):
            raise ProcedureError('source and points: expected settings in braces')
        object.__setattr__(self, 'source', {'kind': 'simulator', **self.source})
        if not isinstance(self.holds, list | tuple) or not self.holds:
            raise ProcedureError('holds: name at least one hold, the reference hold')
        object.__setattr__(self, 'holds', tuple(as_pose(h, f'hold {i + 1}') for i, h in enumerate(self.holds)))
        unknown = sorted(set(self.points) - set(BONES))
        if unknown:
            raise ProcedureError(f'points: unknown bone {", ".join(map(repr, unknown))}; known: femur, tibia')
        for bone, wanted in self.points.items():
            if isinstance(wanted, bool) or not isinstance(wanted, int | list | tuple):
                raise ProcedureError(f'points of the {bone}: expected how many, or a list of points, got {wanted!r}')
            if isinstance(wanted, int):
                n = wanted
            elif any(isinstance(p, bool) or not isinstance(p, str | dict | int) for p in wanted):
                raise ProcedureError(f'points of the {bone}: expected names, own points or a number, got {wanted!r}')
            else:
                n = sum(max(0, p) if isinstance(p, int) else 1 for p in wanted)
            if n < MIN_POINTS:
                raise ProcedureError(f'points of the {bone}: {n}, a bone position needs at least {MIN_POINTS}')
        if self.frames not in ('scan', 'landmarks'):
            raise ProcedureError(f"frames {self.frames!r}: expected 'scan' or 'landmarks'")

    def to_dict(self) -> dict:
        """Every setting as plain JSON values; procedure_from_dict reads it back."""
        return json.loads(json.dumps(asdict(self)))


def procedure_from_dict(values: dict) -> Procedure:
    return from_dict(Procedure, values, 'procedure')


def load(path: str | Path) -> Procedure:
    """The procedure of a JSON file. A relative file name in its source is relative to the JSON file's folder."""
    path = Path(path)
    try:
        values = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ProcedureError(f'{path} is not valid JSON: {error}') from error
    procedure = procedure_from_dict({'name': path.stem, **values})
    return replace(procedure, source={'folder': str(path.resolve().parent), **procedure.source})


def with_setting(procedure: Procedure, key: str, value) -> Procedure:
    """A copy with one setting changed; key is its path, e.g. 'wand.miss_mm', 'points.femur' or 'holds.1.knee'."""
    values = procedure.to_dict()
    for hold in values['holds']:  # a name or hip that was a default stays one, so it follows the new value
        if hold['name'] == Pose(**{**hold, 'name': ''}).name:
            hold['name'] = ''
        if hold['hip'] == HIP_PER_KNEE * hold['knee']:
            hold['hip'] = None
    *parents, last = key.split('.')
    place = values
    try:
        for part in parents:
            place = place[int(part)] if isinstance(place, list) else place.setdefault(part, {})
        place[int(last) if isinstance(place, list) else last] = value
    except (KeyError, IndexError, ValueError, TypeError, AttributeError) as error:
        raise ProcedureError(f'no setting {key!r}') from error
    return procedure_from_dict(values)
