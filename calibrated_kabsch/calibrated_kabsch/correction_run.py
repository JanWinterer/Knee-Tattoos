"""One trial through the estimator with the learned correction (M11): python -m calibrated_kabsch estimate.

The holds shard gives the base calibration (oracle, at the reference hold) and the holds (data/holds.py); the saved
model (core/correction/store.py) and K extra holds give the patient's CorrectionCalibration; the estimator runs it
on every frame of the trial. Writes into the output folder:

    estimates.csv     estimate_sequence: six DOF of the corrected knee pose, first-pass flexion, sd of flexion and
                      varus, policy per DOF, flags, T_00 .. T_33
    bones.npz         frames (P,), corrected bone poses B_FEMUR and B_TIBIA (P, 4, 4) in the trial's coordinates,
                      first-pass knee pose T_FT_first_pass (P, 4, 4); NaN where a frame failed
    errors.csv        with truth only: estimate minus truth per DOF and frame (deg, mm)
    calibration.json  the CorrectionCalibration (P0, B0, holds used, band, gate, flags computed and not computed)
    estimate.json     inputs, model config_hash, K, labels and the summary

Simulator holds and the oracle calibration come from ground truth: every result is CALIB_ORACLE and TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import save as save_calibration
from calibrated_kabsch.core.correction import store
from calibrated_kabsch.core.correction.calibration import FLAG_SEPARATOR, FLAGS, NOT_COMPUTED, calibrate_correction
from calibrated_kabsch.core.estimate import estimate_frame, results_table
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.holds import SimulatorHoldSource
from calibrated_kabsch.data.trial import Trial

logger = logging.getLogger(__name__)

DEFAULT_K = 2
ESTIMATES_CSV = 'estimates.csv'
BONES_NPZ = 'bones.npz'
ERRORS_CSV = 'errors.csv'
CALIBRATION_JSON = 'calibration.json'
ESTIMATE_JSON = 'estimate.json'
SUMMARY_DOFS = ('flexion_deg', 'varus_deg')


def read_trial(path: str | Path) -> tuple[Trial, str | None]:
    """(Trial, body_id) of a dataset shard (.npz) or a saved trial folder (body_id None)."""
    path = Path(path)
    if path.suffix == '.npz':
        shard = dataset.read_shard(path)
        return dataset.trial_from_shard(shard), dataset.shard_info(shard).body.body_id
    return trial_io.load(path), None


def flag_shares(flags) -> dict[str, float]:
    """Share (0 to 1) of the given frames' flag strings that carry each flag of FLAGS."""
    lists = [str(f).split(FLAG_SEPARATOR) for f in flags]
    return {flag: (sum(flag in fl for fl in lists) / len(lists) if lists else float('nan')) for flag in FLAGS}


def run_estimate(trial_path, model_dir, holds_path, out, k: int = DEFAULT_K) -> dict:
    """Write the files of the module docstring into out; returns the estimate.json record."""
    trial, body = read_trial(trial_path)
    holds_shard = dataset.read_shard(holds_path)
    holds_trial, holds_body = dataset.trial_from_shard(holds_shard), dataset.shard_info(holds_shard).body.body_id
    if body is not None and body != holds_body:
        raise ValueError(f'the trial is body {body}, the holds shard body {holds_body}: one body, one camera')
    if trial.side != holds_trial.side or trial.segment_map != holds_trial.segment_map:
        raise ValueError('the trial and the holds shard differ in side or tattoos: same body and camera needed')
    fitted = store.load(model_dir)
    source = SimulatorHoldSource(holds_trial)
    calib = calibrate_correction(source.calibration(), fitted, source.holds(), source.segment_map, k=k)
    frames = trial.frames
    results = [estimate_frame(trial.markers.get(f, {}), trial.segment_map, calib) for f in frames]
    df = results_table(list(frames), results, trial.side)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / ESTIMATES_CSV, index=False)
    nan_pose = np.full((4, 4), np.nan)
    bones = {f'B_{seg}': np.stack([r.B[seg] if r.status == 'OK' else nan_pose for r in results]) for seg in SEGMENTS}
    first = np.stack([r.T_FT_first_pass if r.T_FT_first_pass is not None else nan_pose for r in results])
    np.savez(out / BONES_NPZ, frames=np.asarray(frames), T_FT_first_pass=first, **bones)
    save_calibration(calib, out / CALIBRATION_JSON)
    ok = df['status'] == 'OK'
    summary = {'n_frames': len(df), 'n_ok': int(ok.sum()), 'flag_share_of_ok_frames': flag_shares(df.loc[ok, 'flags'])}
    if trial.truth is not None:
        true = knee_angles.decompose(trial.truth.T_FT[frames], trial.side)
        errors = df[['frame']].copy()
        for dof in knee_angles.DOF:
            errors[dof] = df[dof].to_numpy() - np.asarray(true[dof])
        errors.to_csv(out / ERRORS_CSV, index=False)
        summary['median_abs_error'] = {dof: float(np.nanmedian(np.abs(errors.loc[ok, dof]))) for dof in SUMMARY_DOFS}
    record = {
        'trial': str(trial_path),
        'trial_name': trial.name,
        'holds': str(holds_path),
        'body_id': holds_body,
        'model': str(model_dir),
        'model_config_hash': fitted.config_hash,
        'model_label': fitted.label,
        'k': calib.k,
        'holds_used': list(calib.holds_used),
        'labels': [*fitted.labels, 'CALIB_ORACLE'],
        'label': calib.label,
        'flags_computed': list(FLAGS),
        'flags_not_computed': list(NOT_COMPUTED),
        'summary': summary,
    }
    (out / ESTIMATE_JSON).write_text(json.dumps(record, indent=1) + '\n')
    logger.info('%s: %d of %d frames OK, K = %d', trial.name, summary['n_ok'], summary['n_frames'], calib.k)
    return record


def summary_line(record: dict) -> str:
    """One line: median |flexion| and |varus| error (with truth) and the share of OK frames with each flag."""
    s = record['summary']
    parts = []
    if 'median_abs_error' in s:
        e = s['median_abs_error']
        parts.append(f'median |error| flexion {e["flexion_deg"]:.2f} deg, varus {e["varus_deg"]:.2f} deg')
    shares = ', '.join(f'{flag} {100 * v:.1f} %' for flag, v in s['flag_share_of_ok_frames'].items())
    parts.append(f'flags (share of {s["n_ok"]} OK frames of {s["n_frames"]}): {shares}')
    return f'K = {record["k"]}; ' + '; '.join(parts) + ' [synthetic, TRACKING-ONLY, CALIB_ORACLE]'
