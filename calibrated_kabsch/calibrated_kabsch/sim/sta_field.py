"""A switchable, parametric skin artefact (STA) field for the 6-DOF generator.

ASSUMED: every amplitude and shape parameter here is a test setting chosen by the user, not a measured
soft-tissue value. All amplitudes default to 0, which switches the STA off. Results made with this field
are a test bench for the estimator, not a validation against real tissue.

The displacements are added to the skin vertices after sim/skel6dof.py; the bones are never touched. Each
component is exactly zero at pose 0 (the calibration pose):

rigid       Each segment's skin slides rigidly over its bone by a small rotation and translation that
            are linear in the change of knee flexion and the three hip angles since pose 0. The idea of a
            joint-angle-driven rigid skin motion follows Bonci et al. 2014 (J Biomech,
            doi 10.1016/j.jbiomech.2014.04.029) and Camomilla et al. 2015 (J Biomech,
            doi 10.1016/j.jbiomech.2015.05.007); the coefficients here are random draws from the seed,
            scaled by the amplitude knobs, not their values. The slide is weighted by the skin weights
            (skin_w_femur, skin_w_tibia_chain) and fades to zero across the knee band.
bumps       Smooth Gaussian bumps along the skin normal at random places, growing with the change of
            flexion since pose 0.
hysteresis  A slide of each segment's skin in a random direction (fixed in the bone), whose sign is the
            sign of the flexion velocity: +1 while flexing, -1 while extending, 0 while still.
press       A smooth dent pressed into the skin in every frame where hand_press = 1, at a configurable
            place (height relative to the knee, and side of the leg).

Units: metres and radians in the code. Config values are in mm and deg, as their names say.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data.skel import bone_indices, true_bone_frames
from calibrated_kabsch.sim.motion_table import HIP_COLUMNS, validate_motion_table
from calibrated_kabsch.sim.skel6dof import transform_points
from calibrated_kabsch.sim.tattoo_layout import vertex_normals

STA_VERSION = 'sta 1.0'
ASSUMED_NOTE = 'All STA amplitudes and shapes are ASSUMED test settings, not measured soft-tissue values.'
SEGMENTS = ('FEMUR', 'TIBIA')
SEGMENT_WEIGHT_KEYS = {'FEMUR': 'skin_w_femur', 'TIBIA': 'skin_w_tibia_chain'}
DRIVER_COLUMNS = ('flexion_deg',) + HIP_COLUMNS  # what drives the rigid slide
PRESS_DIRECTIONS = ('anterior', 'posterior', 'medial', 'lateral')
SKEL_UP = np.array([0.0, 1.0, 0.0])  # SKEL world: y up, x subject left, z forward
SKEL_ANTERIOR = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class STAConfig:
    """Settings of the STA field. Every amplitude defaults to 0 (off). All values are ASSUMED.

    rigid_rotation_deg_per_rad: standard deviation of each rigid-slide rotation coefficient, in deg of skin
        rotation per rad of joint angle change.
    rigid_translation_mm_per_rad: the same for the translation coefficients, in mm per rad.
    knee_band_above_mm, knee_band_below_mm: the rigid slide and hysteresis fade from full size at these
        distances above and below the knee joint to zero at the knee joint (defaults as in
        data/skel.dense_trial).
    bump_mm_per_rad: bump height per rad of flexion change.
    bump_count, bump_radius_mm: number and size (Gaussian sigma) of the bumps.
    hysteresis_mm: size of the velocity-signed slide.
    press_depth_mm, press_radius_mm: depth and size (Gaussian sigma) of the hand-press dent.
    press_height_mm: height of the dent's centre above the knee joint at pose 0 (negative = on the shank).
    press_direction: side of the leg the hand presses on: anterior, posterior, medial or lateral.
    """

    version: str = STA_VERSION
    seed: int = 0
    note: str = ASSUMED_NOTE
    rigid_rotation_deg_per_rad: float = 0.0
    rigid_translation_mm_per_rad: float = 0.0
    knee_band_above_mm: float = 100.0
    knee_band_below_mm: float = 50.0
    bump_mm_per_rad: float = 0.0
    bump_count: int = 6
    bump_radius_mm: float = 40.0
    hysteresis_mm: float = 0.0
    press_depth_mm: float = 0.0
    press_radius_mm: float = 40.0
    press_height_mm: float = -120.0
    press_direction: str = 'anterior'

    @property
    def is_off(self) -> bool:
        """True if every amplitude is 0."""
        amplitudes = (
            self.rigid_rotation_deg_per_rad,
            self.rigid_translation_mm_per_rad,
            self.bump_mm_per_rad,
            self.hysteresis_mm,
            self.press_depth_mm,
        )
        return all(amplitude == 0.0 for amplitude in amplitudes)


def config_from_dict(values: dict) -> STAConfig:
    """STAConfig from a dict, for example a parsed JSON file. Keys starting with '_' are comments.

    Args:
        values: field name -> value; missing fields keep their defaults.

    Returns:
        The STAConfig.

    Raises:
        ValueError if a key is not a field of STAConfig or press_direction is unknown.
    """
    known = {field.name for field in fields(STAConfig)}
    settings = {key: value for key, value in values.items() if not key.startswith('_')}
    unknown = sorted(set(settings) - known)
    if unknown:
        raise ValueError(
            f'Unknown STA settings {unknown}. Allowed: {sorted(known)} (keys starting with _ are comments).'
        )
    config = STAConfig(**settings)
    if config.press_direction not in PRESS_DIRECTIONS:
        raise ValueError(f'press_direction must be one of {PRESS_DIRECTIONS}, got {config.press_direction!r}.')
    return config


def load_config(path: str | Path) -> STAConfig:
    """Read an STA config JSON file (see configs/sta_default.json).

    Args:
        path: JSON file.

    Returns:
        The STAConfig.
    """
    return config_from_dict(json.loads(Path(path).read_text()))


def config_to_json(config: STAConfig) -> str:
    """The config as a JSON string, saved in every output as sta_config."""
    return json.dumps(asdict(config), sort_keys=True)


def component_generators(seed: int) -> dict[str, np.random.Generator]:
    """One independent random generator per component, all from one seed.

    Switching one component on or off therefore does not change the random draws of another.

    Args:
        seed: the STA seed.

    Returns:
        'rigid', 'bumps', 'hysteresis' -> numpy Generator.
    """
    child_seeds = np.random.SeedSequence(seed).spawn(3)
    return {
        name: np.random.default_rng(child)
        for name, child in zip(('rigid', 'bumps', 'hysteresis'), child_seeds, strict=True)
    }


def joint_drivers_rad(table: pd.DataFrame) -> np.ndarray:
    """Change of knee flexion and the three hip angles since pose 0.

    Args:
        table: validated motion table.

    Returns:
        (P, 4) radians: flexion, hip flexion, hip adduction, hip rotation, each minus its row-0 value.
    """
    drivers_deg = table[list(DRIVER_COLUMNS)].to_numpy(dtype=float)
    return np.radians(drivers_deg - drivers_deg[0])


def rigid_coefficients(config: STAConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Random linear coefficients of the rigid slide, per segment, from the config's seed.

    Args:
        config: STA settings (seed and the two rigid amplitudes).

    Returns:
        segment -> (rotation_per_driver (3, 4) rad/rad, translation_per_driver (3, 4) m/rad). Column k
        belongs to driver k of joint_drivers_rad; rows are the bone's anatomical X, Y, Z axes.
    """
    return draw_rigid_coefficients(
        component_generators(config.seed)['rigid'],
        config.rigid_rotation_deg_per_rad,
        config.rigid_translation_mm_per_rad,
    )


def draw_rigid_coefficients(
    rng: np.random.Generator, rotation_deg_per_rad: float, translation_mm_per_rad: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The draws of rigid_coefficients from any generator (sim/artefacts/linear_rigid.py: the body's tissue
    stream). Same draws, same order, so the same generator state gives the same coefficients."""
    coefficients = {}
    for segment in SEGMENTS:  # fixed order, so the seed always gives the same coefficients
        rotation_per_driver = rng.normal(size=(3, 4)) * np.radians(rotation_deg_per_rad)
        translation_per_driver = rng.normal(size=(3, 4)) * translation_mm_per_rad / 1000.0
        coefficients[segment] = (rotation_per_driver, translation_per_driver)
    return coefficients


def rigid_slides_in_bone(config: STAConfig, drivers_rad: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The skin's rigid slide relative to each bone, per frame, in the bone's anatomical frame.

    Args:
        config: STA settings.
        drivers_rad: (P, 4) from joint_drivers_rad.

    Returns:
        segment -> (rotations (P, 3, 3), translations (P, 3) in metres). Both are exactly the identity and
        zero where all drivers are 0, in particular at pose 0.
    """
    return linear_slides(rigid_coefficients(config), drivers_rad)


def linear_slides(
    coefficients: dict[str, tuple[np.ndarray, np.ndarray]], drivers_rad: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Slides linear in the drivers: coefficients as from draw_rigid_coefficients, drivers (P, 4) rad.
    Returns segment -> (rotations (P, 3, 3), translations (P, 3) m)."""
    slides = {}
    for segment, (rotation_per_driver, translation_per_driver) in coefficients.items():
        rotation_vectors = drivers_rad @ rotation_per_driver.T  # (P, 3): sum over drivers of coefficient * driver
        translations = drivers_rad @ translation_per_driver.T
        slides[segment] = (Rotation.from_rotvec(rotation_vectors).as_matrix(), translations)
    return slides


def knee_band_fade(heights_m: np.ndarray, config: STAConfig) -> np.ndarray:
    """0 at the knee joint, rising smoothly to 1 at the edges of the knee band and beyond.

    Args:
        heights_m: (V,) pose-0 height of each skin vertex above the knee joint, metres.
        config: STA settings (the band widths).

    Returns:
        (V,) factor in [0, 1]; smoothstep 3 x^2 - 2 x^3 of the distance as a fraction of the band width.
    """
    above = np.clip(heights_m / (config.knee_band_above_mm / 1000.0), 0.0, 1.0)
    below = np.clip(-heights_m / (config.knee_band_below_mm / 1000.0), 0.0, 1.0)
    fraction = np.where(heights_m >= 0.0, above, below)
    return 3.0 * fraction**2 - 2.0 * fraction**3


def skin_heights(npz: dict, side: str) -> np.ndarray:
    """Pose-0 height of every skin vertex above the knee joint (SKEL world y is up).

    Args:
        npz: the 6-DOF npz.
        side: 'right' or 'left'.

    Returns:
        (V,) metres; negative below the knee.
    """
    _, tibia_index = bone_indices(side)
    knee_joint_pose0 = np.asarray(npz['joints'], dtype=float)[0, tibia_index]
    return (np.asarray(npz['skin_verts_no_sta'], dtype=float)[0] - knee_joint_pose0) @ SKEL_UP


def segment_skin_weights(npz: dict, config: STAConfig, side: str) -> dict[str, np.ndarray]:
    """How much of each segment's skin motion a vertex gets: skin weight times the knee-band fade.

    Args:
        npz: the 6-DOF npz with skin_w_femur and skin_w_tibia_chain.
        config: STA settings.
        side: 'right' or 'left'.

    Returns:
        segment -> (V,) weights in [0, 1].
    """
    fade = knee_band_fade(skin_heights(npz, side), config)
    return {segment: np.asarray(npz[key], dtype=float) * fade for segment, key in SEGMENT_WEIGHT_KEYS.items()}


def anatomical_bone_frames(npz: dict, side: str) -> dict[str, np.ndarray]:
    """The true anatomical femur and tibia frames per frame (data/skel.true_bone_frames).

    Returns:
        segment -> (P, 4, 4) T_world_bone.
    """
    T_world_femur, T_world_tibia = true_bone_frames(npz, side)
    return {'FEMUR': T_world_femur, 'TIBIA': T_world_tibia}


def rigid_component(npz: dict, table: pd.DataFrame, config: STAConfig, side: str) -> np.ndarray:
    """Displacement of every skin vertex from the rigid slide of the skin over the bones.

    For each segment, a vertex is taken into the bone frame, moved by the slide there and taken back, and
    the difference is weighted by segment_skin_weights.

    Args:
        npz: the 6-DOF npz (bones already in their final place).
        table: validated motion table.
        config: STA settings.
        side: 'right' or 'left'.

    Returns:
        (P, V, 3) displacement in world coordinates, metres; exactly 0 at pose 0.
    """
    slides = rigid_slides_in_bone(config, joint_drivers_rad(table))
    return slide_displacement(npz, slides, segment_skin_weights(npz, config, side), side)


def slide_displacement(
    npz: dict, slides: dict[str, tuple[np.ndarray, np.ndarray]], weights: dict[str, np.ndarray], side: str
) -> np.ndarray:
    """Displacement of every skin vertex when each segment's skin slides rigidly over its bone.

    Args:
        npz: the 6-DOF npz (bones already in their final place).
        slides: segment -> (rotations (P, 3, 3), translations (P, 3) m), in the bone's anatomical frame.
        weights: segment -> (V,) share of the slide each vertex gets (segment_skin_weights).
        side: 'right' or 'left'.

    Returns:
        (P, V, 3) displacement in world coordinates, metres; 0 where every slide is the identity.
    """
    skin_verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    frames = anatomical_bone_frames(npz, side)
    displacement = np.zeros_like(skin_verts)
    for segment in slides:
        slide_rotations, slide_translations = slides[segment]
        T_world_bone = frames[segment]
        skin_in_bone = transform_points(inv_T(T_world_bone), skin_verts)  # world -> bone frame
        # slide in the bone frame: (R - I) @ v + t, written for row vectors; exactly 0 where R = I and t = 0
        identity = np.eye(3)[None]
        shift_in_bone = (
            np.einsum('pij,pnj->pni', slide_rotations - identity, skin_in_bone) + slide_translations[:, None, :]
        )
        # bone frame -> world for a direction: rotate only
        shift_in_world = np.einsum('pij,pnj->pni', T_world_bone[:, :3, :3], shift_in_bone)
        displacement += weights[segment][None, :, None] * shift_in_world
    return displacement


def outward_vertex_normals(skin_verts: np.ndarray, skin_faces: np.ndarray) -> np.ndarray:
    """Unit vertex normals pointing out of the leg, per frame.

    Args:
        skin_verts: (P, V, 3).
        skin_faces: (F, 3).

    Returns:
        (P, V, 3) unit normals.
    """
    normals = vertex_normals(skin_verts, np.asarray(skin_faces))
    centre = skin_verts[0].mean(axis=0)
    # if most normals point towards the centre at pose 0, the mesh is wound inward: flip them all
    if np.mean(np.sum(normals[0] * (skin_verts[0] - centre), axis=1)) < 0:
        normals = -normals
    return normals


def bump_component(npz: dict, table: pd.DataFrame, config: STAConfig) -> np.ndarray:
    """Displacement along the skin normal from Gaussian bumps that grow with the change of flexion.

    Args:
        npz: the 6-DOF npz.
        table: validated motion table.
        config: STA settings.

    Returns:
        (P, V, 3) displacement, metres; exactly 0 where flexion equals its pose-0 value.
    """
    skin_verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    rng = component_generators(config.seed)['bumps']
    centre_vertices = rng.choice(skin_verts.shape[1], size=config.bump_count, replace=False)
    bump_signs = rng.choice([-1.0, 1.0], size=config.bump_count)  # outward or inward bump
    sigma_m = config.bump_radius_mm / 1000.0
    # squared pose-0 distance of every vertex to every bump centre: (V, bump_count)
    squared_distance = np.sum((skin_verts[0][:, None, :] - skin_verts[0][centre_vertices][None, :, :]) ** 2, axis=-1)
    bump_shape = np.exp(-squared_distance / (2.0 * sigma_m**2)) @ bump_signs  # (V,) sum of signed bumps
    flexion_change_rad = np.abs(joint_drivers_rad(table)[:, 0])
    height_m = config.bump_mm_per_rad / 1000.0 * flexion_change_rad  # (P,)
    normals = outward_vertex_normals(skin_verts, npz['skin_faces'])
    return height_m[:, None, None] * bump_shape[None, :, None] * normals


def flexion_velocity_sign(table: pd.DataFrame) -> np.ndarray:
    """+1 while flexing, -1 while extending, 0 while still; 0 at frame 0 (backward difference).

    Args:
        table: validated motion table.

    Returns:
        (P,) values in {-1, 0, +1}.
    """
    flexion_deg = table['flexion_deg'].to_numpy(dtype=float)
    return np.sign(np.diff(flexion_deg, prepend=flexion_deg[0]))


def hysteresis_component(npz: dict, table: pd.DataFrame, config: STAConfig, side: str) -> np.ndarray:
    """Displacement from a slide of each segment's skin whose sign follows the flexion velocity.

    Args:
        npz: the 6-DOF npz.
        table: validated motion table.
        config: STA settings.
        side: 'right' or 'left'.

    Returns:
        (P, V, 3) displacement, metres; 0 at pose 0 and in still frames.
    """
    rng = component_generators(config.seed)['hysteresis']
    weights = segment_skin_weights(npz, config, side)
    frames = anatomical_bone_frames(npz, side)
    signed_size_m = config.hysteresis_mm / 1000.0 * flexion_velocity_sign(table)  # (P,)
    n_vertices = len(weights['FEMUR'])
    displacement = np.zeros((len(table), n_vertices, 3))
    for segment in SEGMENTS:
        direction_in_bone = rng.normal(size=3)
        direction_in_bone /= np.linalg.norm(direction_in_bone)
        direction_in_world = frames[segment][:, :3, :3] @ direction_in_bone  # (P, 3), turns with the bone
        displacement += signed_size_m[:, None, None] * weights[segment][None, :, None] * direction_in_world[:, None, :]
    return displacement


def press_direction_world(direction: str, side: str) -> np.ndarray:
    """Unit vector in SKEL world pointing to the named side of the leg at pose 0.

    Args:
        direction: anterior, posterior, medial or lateral.
        side: 'right' or 'left'.

    Returns:
        (3,) vector.
    """
    lateral = np.array([-1.0, 0.0, 0.0]) if side == 'right' else np.array([1.0, 0.0, 0.0])  # x = subject left
    return {'anterior': SKEL_ANTERIOR, 'posterior': -SKEL_ANTERIOR, 'lateral': lateral, 'medial': -lateral}[direction]


def press_centre_vertex(npz: dict, config: STAConfig, side: str) -> int:
    """The skin vertex under the centre of the hand.

    Among the vertices within press_radius_mm of press_height_mm (pose-0 height above the knee), the one
    furthest towards press_direction.

    Returns:
        Index into the skin vertices.

    Raises:
        ValueError if no skin vertex lies at that height.
    """
    heights_m = skin_heights(npz, side)
    near_height = np.abs(heights_m - config.press_height_mm / 1000.0) <= config.press_radius_mm / 1000.0
    candidates = np.flatnonzero(near_height)
    if len(candidates) == 0:
        raise ValueError(
            f'No skin vertex lies within {config.press_radius_mm} mm of press_height_mm = '
            f'{config.press_height_mm}. Choose a height on the leg.'
        )
    skin_pose0 = np.asarray(npz['skin_verts_no_sta'], dtype=float)[0]
    reach = skin_pose0[candidates] @ press_direction_world(config.press_direction, side)
    return int(candidates[np.argmax(reach)])


def press_component(npz: dict, table: pd.DataFrame, config: STAConfig, side: str) -> np.ndarray:
    """Displacement into the skin (against the normal) where the hand presses.

    Args:
        npz: the 6-DOF npz.
        table: validated motion table (hand_press column).
        config: STA settings.
        side: 'right' or 'left'.

    Returns:
        (P, V, 3) displacement, metres; 0 in frames with hand_press = 0 (row 0 always has 0).
    """
    skin_verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    centre = press_centre_vertex(npz, config, side)
    sigma_m = config.press_radius_mm / 1000.0
    squared_distance = np.sum((skin_verts[0] - skin_verts[0, centre]) ** 2, axis=-1)  # pose-0 distances
    dent_shape = np.exp(-squared_distance / (2.0 * sigma_m**2))  # (V,), 1 at the centre
    depth_m = config.press_depth_mm / 1000.0 * table['hand_press'].to_numpy(dtype=float)  # (P,)
    normals = outward_vertex_normals(skin_verts, npz['skin_faces'])
    return -depth_m[:, None, None] * dent_shape[None, :, None] * normals  # minus: into the leg


def sta_displacement(npz: dict, table: pd.DataFrame, config: STAConfig, side: str) -> np.ndarray:
    """Sum of the four components. Components with amplitude 0 are skipped (they would add exactly 0).

    Returns:
        (P, V, 3) displacement of every skin vertex, metres.
    """
    table = validate_motion_table(table)
    displacement = np.zeros_like(np.asarray(npz['skin_verts_no_sta'], dtype=float))
    if config.rigid_rotation_deg_per_rad != 0.0 or config.rigid_translation_mm_per_rad != 0.0:
        displacement += rigid_component(npz, table, config, side)
    if config.bump_mm_per_rad != 0.0:
        displacement += bump_component(npz, table, config)
    if config.hysteresis_mm != 0.0:
        displacement += hysteresis_component(npz, table, config, side)
    if config.press_depth_mm != 0.0:
        displacement += press_component(npz, table, config, side)
    return displacement


def apply_sta(npz: dict, table: pd.DataFrame, config: STAConfig, side: str) -> dict:
    """Add the STA field to the skin of a 6-DOF npz (from sim/skel6dof.augment_to_6dof).

    Args:
        npz: the 6-DOF npz with skin_verts_no_sta.
        table: the motion table it was made with.
        config: STA settings.
        side: 'right' or 'left'.

    Returns:
        A new dict: skin_verts = skin_verts_no_sta + sta_displacement, plus sta_displacement (P, V, 3),
        sta_config (JSON string) and sta_seed. Every other array is unchanged.
    """
    displacement = sta_displacement(npz, table, config, side)
    out = dict(npz)
    out.update(
        skin_verts=np.asarray(npz['skin_verts_no_sta'], dtype=float) + displacement,
        sta_displacement=displacement,
        sta_config=config_to_json(config),
        sta_seed=config.seed,
    )
    return out
