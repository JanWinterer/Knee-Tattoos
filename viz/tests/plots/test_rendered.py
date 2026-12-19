"""Rendered-trial figures (knee_viz/plots/rendered.py) on hand-made inputs: no Blender needed.

plot_frames needs rendered colour frames on disk and is not covered here (the render chain needs Blender).
"""

import numpy as np
import pandas as pd

from knee_viz.plots import rendered


def test_notes_name_the_tattoos_without_a_calibration_position():
    segment_map = {1: ('FEMUR', True), 2: ('FEMUR', True), 9: ('TIBIA', True)}
    assert 'frame 0 are never used: [2].' in rendered.notes(segment_map, {1, 9})
    assert 'frame 0 are never used: none.' in rendered.notes(segment_map, {1, 2, 9})


def test_plot_detection_draws(rng, tmp_path):
    n = 200
    det = pd.DataFrame(
        {
            'view_deg': rng.uniform(0, 80, n),
            'size_px': rng.uniform(10, 60, n),
            'valid': (rng.uniform(size=n) < 0.8).astype(int),
            'err_mm': rng.gamma(2.0, 0.5, n),
        }
    )
    det.loc[det['valid'] == 0, 'err_mm'] = np.nan
    path = tmp_path / 'detection.png'
    rendered.plot_detection(det, path, 'synthetic test input')
    assert path.stat().st_size > 10_000
