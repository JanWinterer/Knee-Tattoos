"""Tattoo placement as a dataset setting (M13b; MASTER_PLAN 9 "Strict tattoo placement", PROGRESS.md M13b).

A dataset config without a `placement` key keeps today's layout (sim/shards.body_layout: skin vertices of the
patch region, one layout camera), and its records and hash stay as they were. With one, the layout follows the
rules below (sim/strict_layout.py).

Per segment (SegmentRule):
- sector_deg: allowed azimuth of the outward skin normal at pose 0 in the horizontal plane (SKEL world y up),
  0 deg anterior, 90 deg toward `toward` ('lateral' or 'medial'), both ends included.
- distance: the band along SKEL world y from the knee joint centre at pose 0, above the knee for the FEMUR and
  below it for the TIBIA, both ends included; in mm (distance_unit 'mm') or as fractions of the body's tibia
  length, knee joint centre to ankle joint centre at pose 0 (distance_unit 'tibia_length').

For both segments (Placement):
- max_tilt_deg: a normal further than this from the horizontal plane has no clear sector and is excluded.
- cameras: 'lateral_thigh_anteromedial_shank', the only setup: one camera camera_distance_m lateral of the femur
  band centre, one camera_distance_m along the horizontal anteromedial bisector from the tibia band centre, each
  at its band centre's height and looking at it (band centre: the knee joint centre moved to the middle of the
  segment's distance band). Markers and truth are in the femur camera's frame.
- max_view_deg: every tattoo faces its own camera within this angle in every frame of every motion.
- sites: 'surface', points inside the skin triangles whose three vertices belong to the segment's bone (largest
  SKEL skin weight), moving with the skin by barycentric interpolation; candidates are the centroids of a
  subdivision x subdivision split of every triangle.
- min_spacing_mm: the tattoos of a segment are farthest-point sampled over the admissible points at pose 0, at
  least this far apart. min_tattoos: fewer points at that spacing on any segment of any body stops generation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

TOWARD = ('lateral', 'medial')
DISTANCE_UNITS = ('mm', 'tibia_length')
CAMERA_SETUPS = ('lateral_thigh_anteromedial_shank',)
SITE_KINDS = ('surface',)
PLACEMENT = 'placement'  # the dataset config key
PLACEMENT_LABEL = 'strict tattoo placement (council report 02, A2.7; two cameras)'


@dataclass(frozen=True)
class SegmentRule:
    """Where one segment's tattoos may sit (module docstring)."""

    sector_deg: tuple[float, float]
    toward: str
    distance: tuple[float, float]
    distance_unit: str

    def problems(self, segment: str) -> list[str]:
        out = []
        lo, hi = self.sector_deg
        if not 0.0 <= lo < hi <= 180.0:
            out.append(f'{segment} sector_deg {list(self.sector_deg)}, expected 0 <= low < high <= 180')
        if self.toward not in TOWARD:
            out.append(f'{segment} toward {self.toward!r}, expected one of {TOWARD}')
        if self.distance_unit not in DISTANCE_UNITS:
            out.append(f'{segment} distance_unit {self.distance_unit!r}, expected one of {DISTANCE_UNITS}')
        if not 0.0 <= self.distance[0] < self.distance[1]:
            out.append(f'{segment} distance {list(self.distance)}, expected 0 <= near < far')
        return out

    def band_m(self, tibia_length_m: float) -> tuple[float, float]:
        """The distance band in metres from the knee joint centre (positive), for this body."""
        scale = 1e-3 if self.distance_unit == 'mm' else tibia_length_m
        return self.distance[0] * scale, self.distance[1] * scale


@dataclass(frozen=True)
class Placement:
    """A dataset's placement rules (module docstring). femur, tibia: SegmentRule."""

    femur: SegmentRule
    tibia: SegmentRule
    max_tilt_deg: float = 45.0
    max_view_deg: float = 60.0
    cameras: str = 'lateral_thigh_anteromedial_shank'
    camera_distance_m: float = 0.60
    sites: str = 'surface'
    subdivision: int = 8
    min_spacing_mm: float = 15.0
    min_tattoos: int = 6

    def __post_init__(self):
        problems = self.femur.problems('femur') + self.tibia.problems('tibia')
        if self.cameras not in CAMERA_SETUPS:
            problems.append(f'cameras {self.cameras!r}, expected one of {CAMERA_SETUPS}')
        if self.sites not in SITE_KINDS:
            problems.append(f'sites {self.sites!r}, expected one of {SITE_KINDS}')
        if not 0.0 < self.max_tilt_deg <= 90.0 or not 0.0 < self.max_view_deg < 90.0:
            problems.append('max_tilt_deg must be in (0, 90], max_view_deg in (0, 90)')
        if self.camera_distance_m <= 0 or self.subdivision < 1 or self.min_spacing_mm < 0 or self.min_tattoos < 3:
            problems.append('camera_distance_m > 0, subdivision >= 1, min_spacing_mm >= 0, min_tattoos >= 3 expected')
        if problems:
            raise ValueError('placement: ' + '; '.join(problems))

    def rule(self, segment: str) -> SegmentRule:
        return {'FEMUR': self.femur, 'TIBIA': self.tibia}[segment]

    def to_dict(self) -> dict:
        """Plain JSON values (lists for the pairs), as they go into dataset.json."""
        values = asdict(self)
        for segment in ('femur', 'tibia'):
            values[segment] = {k: list(v) if isinstance(v, tuple) else v for k, v in values[segment].items()}
        return values


def placement_from_dict(values: dict) -> Placement:
    """The Placement of a config file's `placement` value; unknown keys refused."""
    values = dict(values)
    rules = {}
    for segment in ('femur', 'tibia'):
        rule = dict(values.pop(segment, None) or {})
        unknown = sorted(set(rule) - set(SegmentRule.__dataclass_fields__))
        if unknown or set(rule) != set(SegmentRule.__dataclass_fields__):
            raise ValueError(
                f'placement {segment}: keys {sorted(rule)}, expected {sorted(SegmentRule.__dataclass_fields__)}'
            )
        rules[segment] = SegmentRule(
            sector_deg=tuple(float(x) for x in rule['sector_deg']),
            toward=rule['toward'],
            distance=tuple(float(x) for x in rule['distance']),
            distance_unit=rule['distance_unit'],
        )
    unknown = sorted(set(values) - set(Placement.__dataclass_fields__))
    if unknown:
        raise ValueError(f'placement: unknown keys {unknown}')
    return Placement(**rules, **values)
