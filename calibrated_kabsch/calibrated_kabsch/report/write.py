"""write_report: the figures a run folder gets.

Every run with ground truth gets dof.png. Runs with the error split also get errors.png. Rendered trials
also get the detection figures and the 3D viewer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.rendered import is_rendered
from calibrated_kabsch.evaluation.tracker import detection_table
from calibrated_kabsch.report import plots, rendered

GENERIC_NOTES = ['How to read this', '',
                 'Estimation error: the estimator gets the',
                 'true positions of the tattoos the tracker',
                 'saw. What is left is skin moving against',
                 'bone, which a rigid fit cannot see.', '',
                 'Tracking error: the same estimator on the',
                 "tracker's points, compared with its own",
                 'result on the true positions.']


def x_axis(result) -> tuple[np.ndarray, str]:
    """True flexion if the trial has it, else time."""
    t = result.trial
    if t.truth is not None and t.truth.knee_deg is not None:
        return np.asarray(t.truth.knee_deg, dtype=float)[t.frames], 'true knee flexion (deg)'
    return result.estimates['time_s'].to_numpy(), 'time (s)'


def write_report(result, out: str | Path, trial_folder: str | Path | None = None, notes=None) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trial, written = result.trial, []
    if trial.truth is None:
        return written
    x, xlabel = x_axis(result)
    true_df = pd.DataFrame(knee_angles.decompose(trial.truth.T_FT[trial.frames], trial.side))
    plots.plot_dof(result.estimates, true_df, out / 'dof.png', label=result.label, x=x, xlabel=xlabel)
    written.append(out / 'dof.png')
    folder = Path(trial_folder) if trial_folder else None
    is_rend = folder is not None and is_rendered(folder)
    if 'estimation' in result.errors:
        if notes is None:
            notes = rendered.notes(trial, result.calib) if is_rend else GENERIC_NOTES
        n_max = max(sum(1 for s, _ in trial.segment_map.values() if s == seg) for seg in SEGMENTS) + 2
        med, mx = result.marker_err_mm
        plots.plot_error_budget(x, xlabel, result.errors, med, mx, result.estimates['n_markers_femur'],
                                result.estimates['n_markers_tibia'], out / 'errors.png',
                                f'{trial.source.split(",")[0]}: skin drift vs camera tracking', result.label,
                                notes=notes, n_max=n_max,
                                n_rejected_femur=result.estimates.get('n_rejected_femur'),
                                n_rejected_tibia=result.estimates.get('n_rejected_tibia'))
        written.append(out / 'errors.png')
    if is_rend:
        from calibrated_kabsch.report.skel_viewer import write_viewer
        det = detection_table(folder)
        det.to_csv(out / 'detections.csv', index=False)
        B_est = {seg: np.array([r.B[seg] if r.status == 'OK' else np.full((4, 4), np.nan) for r in result.results])
                 for seg in SEGMENTS}
        rendered.plot_detection(det, out / 'detection.png', result.label)
        rendered.plot_frames(folder, det, trial, B_est, out / 'frames.png', result.label)
        written += [out / 'detection.png', out / 'frames.png', write_viewer(folder, trial, result, det, out)]
    return written
