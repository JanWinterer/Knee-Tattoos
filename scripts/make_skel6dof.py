"""
Make a 6-DOF knee npz: the tibia moves relative to the femur in all six degrees of freedom, with exact
ground truth, plus an optional skin artefact (STA) field with ASSUMED amplitudes. It is a test bench for
the estimator, not a model of real tissue.

Input: an npz posed with the motion's flexion and hip angles, i.e. one of
    output/skel6dof/skel_export_<motion>_<gender>_<side>.npz   from scripts/knee_bend_export.py --motion (SKEL)
    output/skel6dof/skel_export_<motion>_standin_<side>.npz    from calibrated_kabsch/scripts/make_standin_npz.py --motion

Run from the repo root:
    python scripts/make_skel6dof.py --npz <export.npz> --motion exam [--sta configs/sta_default.json] [--seed 0]

Output: output/skel6dof/skel6dof_<motion>_<gender>_<side>_seed<k>.npz, with the schema of the knee-bend
export plus dof_true, dof_columns, skin_verts_no_sta, motion_table, motion_columns, sta_config, sta_seed,
sta_displacement, tibia_world_delta, generator_version and label. Check it with scripts/check_export.py.
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import true_T_FT
from calibrated_kabsch.sim import sta_field
from calibrated_kabsch.sim.motion_presets import PRESET_NOTE, PRESETS, load_motion
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Make a 6-DOF knee npz from a SKEL or stand-in export.')
    parser.add_argument('--npz', required=True, help='export posed with the motion (flexion and hip angles)')
    parser.add_argument('--motion', required=True, help=f'motion preset ({", ".join(sorted(PRESETS))}) or CSV')
    parser.add_argument('--sta', help='STA config JSON (e.g. configs/sta_default.json); default: STA off')
    parser.add_argument(
        '--seed',
        type=int,
        help='STA seed (overrides the one in the config) and seed of the random preset; default: the config seed, or 0',
    )
    parser.add_argument(
        '--out', help='output npz (default output/skel6dof/skel6dof_<motion>_<gender>_<side>_seed<k>.npz)'
    )
    return parser.parse_args()


def sta_config_for(sta_path: str | None, seed: int | None) -> sta_field.STAConfig:
    """The STA config from the file (or all off), with the seed overridden if one is given."""
    config = sta_field.load_config(sta_path) if sta_path else sta_field.STAConfig()
    if seed is not None:
        config = dataclasses.replace(config, seed=seed)
    return config


def largest_truth_error(npz_path: Path, side: str) -> tuple[float, float]:
    """Read the written file back and compare decompose(true_T_FT) with dof_true.

    Returns:
        (largest angle error in deg, largest shift error in mm) over all frames.
    """
    written = io.load_npz(npz_path)
    knee_values = knee_angles.decompose(true_T_FT(written, side), side)
    errors = [
        np.abs(knee_values[str(name)] - written['dof_true'][:, k]).max()
        for k, name in enumerate(written['dof_columns'])
    ]
    return max(errors[:3]), max(errors[3:])


def main() -> None:
    args = read_arguments()
    npz = io.load_npz(args.npz)
    side, gender = str(npz['side']), str(npz['gender'])
    config = sta_config_for(args.sta, args.seed)
    table, motion_name = load_motion(args.motion, seed=config.seed)

    out_data = augment_to_6dof(npz, table, side)
    out_data = sta_field.apply_sta(out_data, table, config, side)
    is_preset = args.motion in PRESETS
    out_data.update(
        motion_name=motion_name,
        source_npz=str(Path(args.npz).resolve()),
        motion_note=PRESET_NOTE if is_preset else f'motion table from {Path(args.motion).resolve()}',
        sta_note=sta_field.ASSUMED_NOTE,
    )

    default_out = REPO_ROOT / 'output' / 'skel6dof' / f'skel6dof_{motion_name}_{gender}_{side}_seed{config.seed}.npz'
    out_path = save_npz(out_data, args.out or default_out)

    correction_deg = np.degrees(Rotation.from_matrix(out_data['tibia_world_delta'][:, :3, :3]).magnitude())
    sta_mm = np.linalg.norm(out_data['sta_displacement'], axis=-1) * 1000.0
    angle_error, shift_error = largest_truth_error(out_path, side)
    print(f'{gender} {side}, motion {motion_name}: {len(table)} frames')
    print(f'tibia correction: largest rotation {correction_deg.max():.3f} deg')
    print(
        f'STA ({"off" if config.is_off else "on, ASSUMED amplitudes"}): largest skin displacement {sta_mm.max():.2f} mm'
    )
    print(f'truth check: decompose(true_T_FT) - dof_true, largest {angle_error:.1e} deg, {shift_error:.1e} mm')
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
