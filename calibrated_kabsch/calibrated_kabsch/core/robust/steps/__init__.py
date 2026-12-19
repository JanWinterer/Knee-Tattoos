"""The methods the robust fit can include, one file each. Every method is a small frozen dataclass that holds
its own settings and does one thing. There are two kinds:

Before-fit steps (run once, before the first Kabsch fit):
    distance_pregate.py  DistancePregate   drop tattoos whose distances to the others changed too much

    Interface:  name: str
                keep(calibration_points (n, 3) m, current_points (n, 3) m) -> (n,) bool, True = kept

Reweighting steps (run in every iteration of the reweighting loop, after a fit):
    residual_gate.py     ResidualGate      weight 0 for tattoos far from their fitted position, else 1
    huber.py             HuberWeights      weight 1 near the fit, falling as c / u beyond c, never 0
    tukey.py             TukeyWeights      weight falling smoothly from 1 to 0 at c, 0 beyond

    Interface:  name: str
                weights(scaled_residuals (n,) unitless) -> (n,) float in [0, 1]

    scaled_residual = residual distance (mm) / robust scale of all residuals (mm), see ../scale.py.
    The weights of all reweighting steps are multiplied, so their order does not matter: a gate is a weight
    of 0 or 1, a soft weight anything in between.

Which steps a fit includes is decided in one place: RobustConfig.steps() in ../config.py. To add a method:
write a new file here with one of the two interfaces, add its switch and settings to RobustConfig, and add
one line to RobustConfig.steps(). The loop in ../fit.py does not change.
"""

from calibrated_kabsch.core.robust.steps.distance_pregate import DistancePregate
from calibrated_kabsch.core.robust.steps.huber import HuberWeights
from calibrated_kabsch.core.robust.steps.residual_gate import ResidualGate
from calibrated_kabsch.core.robust.steps.tukey import TukeyWeights

__all__ = ['DistancePregate', 'HuberWeights', 'ResidualGate', 'TukeyWeights']
