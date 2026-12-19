"""Write off_baseline.npz: the estimator output before the robust fit existed, for test 1 ("off means identical").

This script was run once, on the code before core/robust/ was added (see docs/ROBUST_FIT_CHANGES.md,
milestone 1). It stores the input points, the calibration and the estimate_sequence output. The test feeds
the stored input to today's estimator with every robust part off and checks that every shared column is
bit-identical to the stored output.

Input: the stand-in mesh, exam motion, STA field from configs/sta_default.json, 12 dense skin-vertex
markers per segment, plus camera noise and rare outliers with the numbers of sim/scenario.NOISE (seeded).

    python calibrated_kabsch/tests/core/robust/data/make_off_baseline.py

Do not re-run it after the estimator changes: it would record the new code's output, not the old one's.
The numbers are bit-exact only on the same numpy/LAPACK build; on another machine the SVD may differ in
the last bit (see the docstring of the test).
"""

import tempfile
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import calibration
from calibrated_kabsch.core.estimate import estimate_sequence
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim import sta_field
from calibrated_kabsch.sim.motion_presets import load_motion
from calibrated_kabsch.sim.scenario import NOISE
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz

OUT = Path(__file__).resolve().parent / 'off_baseline.npz'
NOISE_SEED = 11


def add_camera_noise(markers: dict, seed: int) -> dict:
    """Gaussian noise per marker (sigma_xy on x and y, sigma_z on z) and rare outliers on z, from NOISE."""
    rng = np.random.default_rng(seed)
    sigma_m = np.array([NOISE['sigma_xy_mm'], NOISE['sigma_xy_mm'], NOISE['sigma_z_mm']]) / 1000.0
    noisy = {}
    for frame in sorted(markers):
        noisy[frame] = {}
        for marker_id in sorted(markers[frame]):
            error_m = rng.normal(size=3) * sigma_m
            if rng.random() < NOISE['outlier_rate']:
                error_m[2] += rng.choice([-1.0, 1.0]) * NOISE['outlier_mm'] / 1000.0
            noisy[frame][marker_id] = markers[frame][marker_id] + error_m
    return noisy


def main() -> None:
    table, motion_name = load_motion('exam')
    with tempfile.TemporaryDirectory() as folder:
        export = make_standin_npz('right', Path(folder) / 'export.npz', motion=table)
        data = augment_to_6dof(io.load_npz(export), table, 'right')
        data = sta_field.apply_sta(data, table, sta_field.load_config(REPO / 'configs/sta_default.json'), 'right')
        data.update(motion_name=motion_name, source_npz=str(export), motion_note='test', sta_note='test')
        trial = dense_trial(save_npz(data, Path(folder) / 'skel6dof_exam_standin_right_seed0.npz'))
    markers = add_camera_noise(trial.markers, NOISE_SEED)
    frames = sorted(markers)
    marker_ids = sorted(trial.segment_map)
    calib = calibration.calibrate_oracle(
        markers[0], trial.segment_map, trial.truth.B_F[0], trial.truth.B_T[0], trial.side, 0
    )
    table_out = estimate_sequence(markers, trial.segment_map, calib)
    points = np.array([[markers[frame][marker_id] for marker_id in marker_ids] for frame in frames])
    numeric_columns = [c for c in table_out.columns if c != 'status']
    np.savez(
        OUT,
        frames=np.array(frames),
        marker_ids=np.array(marker_ids),
        points=points,
        segments=np.array([trial.segment_map[m][0] for m in marker_ids]),
        side=trial.side,
        B0_femur=calib.B0['FEMUR'],
        B0_tibia=calib.B0['TIBIA'],
        P0_ids=np.array(marker_ids),
        P0_points=np.array([markers[0][m] for m in marker_ids]),
        columns=np.array(numeric_columns),
        values=table_out[numeric_columns].to_numpy(dtype=float),
        status=table_out['status'].to_numpy(dtype=str),
    )
    print(f'Wrote {OUT}: {len(frames)} frames, status {table_out["status"].value_counts().to_dict()}')


if __name__ == '__main__':
    main()
