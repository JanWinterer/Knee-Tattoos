"""Colours, axis style and DOF labels shared by all figures."""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402,F401  (re-exported for the other report modules)

from calibrated_kabsch.core import knee_angles  # noqa: E402
from calibrated_kabsch.evaluation.metrics import SOURCE_NAMES  # noqa: E402

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TRUTH = '#8a8a8a'
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'

LABELS = {
    'flexion_deg': 'Flexion',
    'varus_deg': 'Varus (+) / valgus',
    'ie_deg': 'Internal (+) / external rot.',
    'ml_mm': 'Lateral (+) shift',
    'ap_mm': 'Anterior (+) drawer',
    'pd_mm': 'Distraction (+)',
}
UNITS = {k: ('deg' if k.endswith('_deg') else 'mm') for k in knee_angles.DOF}
SOURCES = [
    (src, name, {'estimation': BLUE, 'tracking': ORANGE, 'total': AQUA}[src]) for src, name in SOURCE_NAMES.items()
]


def style_axis(ax, ylabel: str = '') -> None:
    """Recessive axes: light grid, no top/right spines, secondary text ink."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT_2, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=8)
