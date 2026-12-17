"""Interactive page comparing multi-pose calibration variants on SKEL 6-DOF trials (page: templates/multi_pose.html).

For several evaluation trials and every variant, the page shows: the SKEL leg in 3D with the true bones and
the estimated tibia; which calibration poses each variant uses at each frame; the error of each DOF over the
trial (against time or against flexion); how much rigid skin slide each variant's bone frame leaves in the
pose; the calibration poses with their spread and leave-one-pose-out scores; and summary numbers.

All coordinates are SKEL world (metres, y up). scripts/make_multi_pose_viewer.py makes the trials and one run
folder per trial and variant. This module reads the run folders (calib.json, the tables), their
diagnostics.npz (X = B @ inv(B0_used) and the slide it leaves, evaluation/diagnostics.py) and the trial
folder named in run.json, and only turns them into the page's data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.estimate import T_from_df
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import io, run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.evaluation.diagnostics import key
from knee_viz.viewers import page
from knee_viz.viewers.payload import b64, bone_world_frames, bones_payload, dof_summary, mat12_list, rounded

TEMPLATE = 'multi_pose.html'


@dataclass
class EvaluationTrial:
    """One evaluation trial on the page: its key and texts, one run folder per variant in page order (all
    calibrated on the same calibration trial), and its phases for shading ([{'name', 'start', 'end',
    'shade'}], end exclusive)."""

    key: str
    name: str
    note: str
    runs: dict[str, Path] = field(default_factory=dict)
    phases: list = field(default_factory=list)


def flat12(transforms: np.ndarray) -> str:
    """(P, 4, 4) -> base64 float32 of the top three rows, 12 numbers per frame."""
    return b64(transforms[:, :3, :].reshape(len(transforms), 12), np.float32)


def first_pass_flexion_deg(estimates) -> np.ndarray:
    """Per frame flexion of the first pass; NaN everywhere when no frame had one (results_table then leaves the
    column out)."""
    if 'flexion_first_pass_deg' in estimates:
        return estimates['flexion_first_pass_deg'].to_numpy(dtype=float)
    return np.full(len(estimates), np.nan)


def run_payload(run_dir: Path) -> dict:
    """Everything the page needs about one variant on one trial."""
    run = run_folder.read(run_dir)
    diag = run_folder.read_diagnostics(run_dir)
    estimates, errors = run.estimates, run.errors['total']
    return {
        'mode_used': run.calib['multi_pose']['mode_name'],
        'err': {dof: rounded(errors[dof], 3) for dof in knee_angles.DOF},
        'status': list(estimates['status']),
        'T_FT': flat12(T_from_df(estimates)),
        'X_F': flat12(diag['X_femur']),
        'X_T': flat12(diag['X_tibia']),
        'weights': b64(diag['pose_weights'], np.float32),
        'first_flexion_deg': rounded(first_pass_flexion_deg(estimates), 2),
        'rot_err_deg': rounded(diag['rot_err_deg'], 3),
        'trans_err_mm': rounded(diag['trans_err_mm'], 2),
        'slide_left_mm': {seg: rounded(diag[key('absorbed_rms_mm', seg)], 2) for seg in SEGMENTS},
        'summary': dof_summary(errors),
        'frames_ok': int((estimates['status'] == 'OK').sum()),
    }


def trial_payload(evaluation: EvaluationTrial) -> dict:
    """Skin, true bones, tattoos, skin motion against the bone since the reference pose, and every run.
    The trial-level arrays come from the first run: every variant ran on the same trial and calibration."""
    first = next(iter(evaluation.runs.values()))
    trial = trial_io.load(run_folder.read(first).meta['trial_folder'])
    diag = run_folder.read_diagnostics(first)
    npz = io.load_npz(trial.extras['npz'])
    truth = trial.truth
    world = bone_world_frames(npz, {'B_F': truth.B_F, 'B_T': truth.B_T}, trial.side)
    return {
        'key': evaluation.key,
        'name': evaluation.name,
        'note': evaluation.note,
        'n': len(truth.T_FT),
        'phases': evaluation.phases,
        'truth': {
            'dof': {k: rounded(v, 3) for k, v in knee_angles.decompose(truth.T_FT, trial.side).items()},
            'B_F': mat12_list(truth.B_F),
            'B_T': mat12_list(truth.B_T),
            'T_FT': mat12_list(truth.T_FT),
        },
        'bone_frames': {str(label): mat12_list(transforms) for label, transforms in world.items()},
        'skin': b64(npz['skin_verts'], np.float32),
        'Q': b64(diag['Q'], np.float32),
        'GP0': b64(diag['GP0'], np.float32),
        'P0': rounded(diag['P0'], 6),
        'skin_motion_rms': {seg: rounded(diag[key('skin_motion_rms_mm', seg)], 2) for seg in SEGMENTS},
        'runs': {name: run_payload(run_dir) for name, run_dir in evaluation.runs.items()},
    }


def poses_payload(run_dir: Path) -> dict:
    """The calibration poses, the spread of their B0_k around the average and the leave-one-pose-out scores."""
    stored = run_folder.read(run_dir).calib['multi_pose']
    diag = run_folder.read_diagnostics(run_dir)
    spread = {
        seg: [
            {'rotation_deg': round(float(rotation), 3), 'translation_mm': round(float(translation), 2)}
            for rotation, translation in zip(
                diag[key('pose_spread_rotation_deg', seg)], diag[key('pose_spread_translation_mm', seg)], strict=True
            )
        ]
        for seg in SEGMENTS
    }
    return {
        'labels': list(stored['labels']),
        'flexion_deg': rounded(stored['flexion_deg'], 2),
        'spread': spread,
        'frames': [[int(f[0]), int(f[-1])] for f in stored['pose_frames']],
        'loo': stored['loo_scores'],
        'held_out': stored['config']['loo_held_out'],
    }


def variants_of(runs: dict[str, Path]) -> list[dict]:
    """Each variant's name, mode and settings, from the run folders' calib.json."""
    out = []
    for name, run_dir in runs.items():
        config = run_folder.read(run_dir).calib['multi_pose']['config']
        out.append({'key': name, 'mode': config['mode'], 'settings': config})
    return out


def build_payload(trials: list[EvaluationTrial], main_variants: list[str], label: str, notes: list[str]) -> dict:
    """The page's data.

    Args:
        trials: evaluation trials with their run folders (same variants, same calibration, same tattoos).
        main_variants: names shown as chips with fixed colours; the first is the single-pose baseline.
        label: line under the title. notes: provenance lines for the footer.
    """
    first_run = next(iter(trials[0].runs.values()))
    trial = trial_io.load(run_folder.read(first_run).meta['trial_folder'])
    diag = run_folder.read_diagnostics(first_run)
    npz, side = io.load_npz(trial.extras['npz']), trial.side
    _, tibia_index = bone_indices(side)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, tibia_index]
    world = bone_world_frames(npz, {'B_F': trial.truth.B_F, 'B_T': trial.truth.B_T}, side)
    bones = [{key: value for key, value in bone.items() if key != 'frames'} for bone in bones_payload(npz, world, side)]
    return {
        'label': label,
        'notes': notes,
        'side': side,
        'knee0': rounded(knee0, 4),
        'dof': list(knee_angles.DOF),
        'variants': variants_of(trials[0].runs),
        'main': main_variants,
        'poses': poses_payload(first_run),
        'tattoos': {
            'ids': [int(m) for m in diag['ids']],
            'seg': [str(s) for s in diag['segment']],
            'height_mm': rounded((diag['P0'] - knee0)[:, 1] * 1000.0, 0),
        },
        'skin': {'nv': int(np.asarray(npz['skin_verts']).shape[1]), 'faces': b64(npz['skin_faces'], np.uint32)},
        'bones': bones,
        'trials': [trial_payload(t) for t in trials],
    }


def write_viewer(payload: dict, out: str | Path) -> Path:
    """Write the page with the data and the JavaScript inlined (one file, works offline)."""
    return page.write_page(out, TEMPLATE, 'MP_DATA', payload)
