"""write_report: the figures of a run folder (python -m knee_viz report <run_dir>).

Every run with ground truth gets dof.png. Runs with the error split also get errors.png. Rendered trials
also get detections.csv, detection.png and frames.png, drawn from the trial folder named in run.json, and the
3D viewer (viewer.html and web/, viewers/skel.py). Layout trials (a scene.npz from sim/tattoo_layout.py, no
render) get the 3D viewer without camera images. Reads saved files only (calibrated_kabsch/data/run_folder.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from calibrated_kabsch.data import run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.rendered import SCENE_FILE, is_rendered
from calibrated_kabsch.evaluation.tracker import detection_table
from knee_viz.plots import rendered
from knee_viz.plots import run as plots
from knee_viz.viewers import skel

logger = logging.getLogger(__name__)

GENERIC_NOTES = [
    'How to read this',
    '',
    'Estimation error: the estimator gets the',
    'true positions of the tattoos the tracker',
    'saw. What is left is skin moving against',
    'bone, which a rigid fit cannot see.',
    '',
    'Tracking error: the same estimator on the',
    "tracker's points, compared with its own",
    'result on the true positions.',
]


def x_axis(run: run_folder.RunFolder) -> tuple[np.ndarray, str]:
    """True flexion if the trial has it, else time."""
    if run.truth is not None and 'knee_deg' in run.truth:
        return run.truth['knee_deg'].to_numpy(), 'true knee flexion (deg)'
    return run.estimates['time_s'].to_numpy(), 'time (s)'


def calibrated_ids(calib: dict) -> set[int]:
    """Tattoo ids that have a calibration position (P0 of calib.json, any segment)."""
    return {int(marker_id) for points in calib['P0'].values() for marker_id in points}


def scene_trial_folder(meta: dict) -> Path | None:
    """The trial folder of run.json if it holds a scene (rendered or layout trial), else None. Warns when the
    folder is named but gone, because then the rendered figures and the viewer are skipped."""
    if not meta.get('trial_folder'):
        return None
    folder = Path(meta['trial_folder'])
    if not folder.is_dir():
        logger.warning('trial folder %s (run.json) not found: no rendered-trial figures', folder)
        return None
    return folder if (folder / SCENE_FILE).exists() else None


def write_report(run_dir: str | Path) -> list[Path]:
    """Draw the figures of one run folder into it, and for a rendered or layout trial its 3D viewer. Returns
    the files written; none without ground truth."""
    run = run_folder.read(run_dir)
    out, meta, est = run.path, run.meta, run.estimates
    written = []
    if run.truth is None:
        return written
    x, xlabel = x_axis(run)
    plots.plot_dof(est, run.truth, out / 'dof.png', label=meta['label'], x=x, xlabel=xlabel)
    written.append(out / 'dof.png')
    scene_folder = scene_trial_folder(meta)
    folder = scene_folder if scene_folder is not None and is_rendered(scene_folder) else None
    trial = trial_io.load(folder) if folder is not None else None
    if 'estimation' in run.errors:
        notes = rendered.notes(trial.segment_map, calibrated_ids(run.calib)) if trial is not None else GENERIC_NOTES
        plots.plot_error_budget(
            x,
            xlabel,
            run.errors,
            run.marker_errors['median_mm'].to_numpy(),
            run.marker_errors['max_mm'].to_numpy(),
            est['n_markers_femur'],
            est['n_markers_tibia'],
            out / 'errors.png',
            f'{meta["trial_source"].split(",")[0]}: skin drift vs camera tracking',
            meta['label'],
            notes=notes,
            n_max=max(meta['tattoos_per_segment'].values()) + 2,
            n_rejected_femur=est.get('n_rejected_femur'),
            n_rejected_tibia=est.get('n_rejected_tibia'),
        )
        written.append(out / 'errors.png')
    if trial is not None:
        det = detection_table(folder)
        det.to_csv(out / 'detections.csv', index=False)
        bones = run_folder.read_bone_frames(out)
        B_est = {'FEMUR': bones['B_F'], 'TIBIA': bones['B_T']}
        rendered.plot_detection(det, out / 'detection.png', meta['label'])
        rendered.plot_frames(folder, det, trial, B_est, out / 'frames.png', meta['label'])
        written += [out / 'detection.png', out / 'frames.png', skel.write_viewer(out)]
    elif scene_folder is not None:
        written.append(skel.write_viewer(out))  # layout trial: the viewer without camera images
    return written
