"""Interactive page comparing robust fit settings on a SKEL 6-DOF trial (page: templates/robust.html).

The page shows, for several data scenarios and every robust preset: the SKEL leg in 3D with the true bones,
the estimated tibia (placed with the estimated knee pose on the true femur), the tattoos coloured by their
robust weight and lines to where the bone and the fit would put them; the error of each DOF over time;
how much of the skin motion a rigid fit absorbs into the pose and how much is left as residual; a tattoo x
frame map of weights, residuals and distance changes; and summary numbers.

All coordinates are SKEL world (metres, y up). scripts/make_robust_viewer.py makes the scenario trials and
one run folder per preset. This module reads the run folders, their diagnostics.npz (the decomposition,
evaluation/diagnostics.py) and the trial folder named in run.json, and only turns them into the page's data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.estimate import T_from_df
from calibrated_kabsch.core.robust import RobustConfig
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import io, run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.evaluation import diagnostics
from calibrated_kabsch.evaluation.diagnostics import key
from knee_viz.viewers import page
from knee_viz.viewers.payload import b64, bone_world_frames, bones_payload, dof_summary, mat12_list, rounded

TEMPLATE = 'robust.html'


@dataclass
class Scenario:
    """One data scenario on the page: its texts, which skin mesh to draw ('sta' or 'no_sta'), and one run folder
    per robust preset, in page order (all on the same trial; its trial.json extras may list the (frame, id)
    pairs corrupted on purpose under 'corrupted')."""

    key: str
    name: str
    note: str
    skin: str
    runs: dict[str, Path] = field(default_factory=dict)


def flat12(transforms: np.ndarray) -> str:
    """(P, 4, 4) -> base64 float32 of the top three rows, 12 numbers per frame."""
    return b64(transforms[:, :3, :].reshape(len(transforms), 12), np.float32)


def run_payload(run_dir: Path, corrupted: set) -> dict:
    """Everything the page needs about one preset on one scenario."""
    run = run_folder.read(run_dir)
    diag = run_folder.read_diagnostics(run_dir)
    estimates, errors = run.estimates, run.errors['total']
    frames, ids = [int(f) for f in diag['frame']], [int(m) for m in diag['ids']]
    weights, reasons = diag['weight'], diag['reason']
    return {
        'err': {dof: rounded(errors[dof], 3) for dof in knee_angles.DOF},
        'est': {dof: rounded(estimates[dof], 3) for dof in knee_angles.DOF},
        'status': list(estimates['status']),
        'T_FT': flat12(T_from_df(estimates)),
        'M_F': flat12(diag['M_femur']),
        'M_T': flat12(diag['M_tibia']),
        'weight': b64(weights, np.float32),
        'reason': b64(reasons, np.uint8),
        'residual_mm': b64(diag['residual_mm'], np.float32),
        'rot_err_deg': rounded(diag['rot_err_deg'], 3),
        'trans_err_mm': rounded(diag['trans_err_mm'], 2),
        'decomposition': {
            seg: {
                'absorbed': rounded(diag[key('absorbed_rms_mm', seg)], 2),
                'residual': rounded(diag[key('residual_rms_mm', seg)], 2),
            }
            for seg in SEGMENTS
        },
        'scale_mm': {seg: rounded(diag[key('scale_mm', seg)], 2) for seg in SEGMENTS},
        'summary': dof_summary(errors),
        'counts': {
            'frames_ok': int((estimates['status'] == 'OK').sum()),
            'rejected_femur': int(estimates['n_rejected_femur'].sum()),
            'rejected_tibia': int(estimates['n_rejected_tibia'].sum()),
            'failures': {
                status: int(count) for status, count in estimates['status'].value_counts().items() if status != 'OK'
            },
        },
        'detection': diagnostics.detection_counts(corrupted, frames, ids, weights, reasons),
    }


def scenario_payload(scenario: Scenario) -> dict:
    """Markers, scenario-level measures (skin motion vs bone, pre-gate distance changes) and every run.
    The scenario-level arrays come from the first run: every preset ran on the same trial and calibration."""
    first = next(iter(scenario.runs.values()))
    trial = trial_io.load(run_folder.read(first).meta['trial_folder'])
    diag = run_folder.read_diagnostics(first)
    frames, ids = [int(f) for f in diag['frame']], [int(m) for m in diag['ids']]
    corrupted = {(int(frame), int(marker_id)) for frame, marker_id in trial.extras.get('corrupted', [])}
    corrupted_mask = np.array([[(frame, marker_id) in corrupted for marker_id in ids] for frame in frames])
    return {
        'key': scenario.key,
        'name': scenario.name,
        'note': scenario.note,
        'skin': scenario.skin,
        'Q': b64(diag['Q'], np.float32),
        'GP0': b64(diag['GP0'], np.float32),
        'P0': rounded(diag['P0'], 6),
        'corrupted': b64(corrupted_mask, np.uint8),
        'skin_motion_mm': b64(diag['skin_motion_mm'], np.float32),
        'skin_motion_rms': {seg: rounded(diag[key('skin_motion_rms_mm', seg)], 2) for seg in SEGMENTS},
        'pregate_change_mm': b64(diag['pregate_change_mm'], np.float32),
        'runs': {name: run_payload(run_dir, corrupted) for name, run_dir in scenario.runs.items()},
    }


def presets_of(runs: dict[str, Path]) -> list[dict]:
    """Each preset's name, the steps it runs and its settings, from the run folders' run.json."""
    out = []
    for name, run_dir in runs.items():
        settings = run_folder.read(run_dir).meta['config']['estimator']['robust']
        config = RobustConfig.from_dict(settings)
        out.append({'key': name, 'parts': list(config.parts_on), 'settings': config.to_dict()})
    return out


def build_payload(scenarios: list[Scenario], phases: list[dict], label: str, notes: list[str]) -> dict:
    """The page's data.

    Args:
        scenarios: the data scenarios with their run folders (same presets in the same order, same trial
            truth and tattoos).
        phases: [{'name', 'start', 'end', 'stress'}] frame ranges of the motion's phases (end exclusive).
        label: line shown under the title on the page.
        notes: extra provenance lines for the footer.
    """
    first_run = next(iter(scenarios[0].runs.values()))
    trial = trial_io.load(run_folder.read(first_run).meta['trial_folder'])
    diag = run_folder.read_diagnostics(first_run)
    npz = io.load_npz(trial.extras['npz'])
    side, truth = trial.side, trial.truth
    _, tibia_index = bone_indices(side)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, tibia_index]
    world_frames = bone_world_frames(npz, {'B_F': truth.B_F, 'B_T': truth.B_T}, side)
    height_mm = (diag['P0'] - knee0)[:, 1] * 1000.0  # SKEL world y is up; leg straight at the calibration pose
    return {
        'label': label,
        'notes': notes,
        'side': side,
        'n': len(truth.T_FT),
        'knee0': rounded(knee0, 4),
        'phases': phases,
        'reasons': diagnostics.REASONS,
        'down_weighted_below': diagnostics.DOWN_WEIGHTED_BELOW,
        'dof': list(knee_angles.DOF),
        'truth': {
            'dof': {k: rounded(v, 3) for k, v in knee_angles.decompose(truth.T_FT, side).items()},
            'B_F': mat12_list(truth.B_F),
            'B_T': mat12_list(truth.B_T),
            'T_FT': mat12_list(truth.T_FT),
        },
        'presets': presets_of(scenarios[0].runs),
        'tattoos': {
            'ids': [int(m) for m in diag['ids']],
            'seg': [str(s) for s in diag['segment']],
            'height_mm': rounded(height_mm, 0),
        },
        'skin': {
            'nv': int(np.asarray(npz['skin_verts']).shape[1]),
            'faces': b64(npz['skin_faces'], np.uint32),
            'sta': b64(npz['skin_verts'], np.float32),
            'no_sta': b64(npz.get('skin_verts_no_sta', npz['skin_verts']), np.float32),
        },
        'bones': bones_payload(npz, world_frames, side),
        'scenarios': [scenario_payload(s) for s in scenarios],
    }


def write_viewer(payload: dict, out: str | Path) -> Path:
    """Write the page with the data and the JavaScript inlined (one file, works offline)."""
    return page.write_page(out, TEMPLATE, 'RV_DATA', payload)
