"""How mode 'auto' picks a mode, from the leave-one-pose-out scores (../leave_one_out.py). One file per rule.

    fixed.py             always the same mode (for tests, or to switch auto off without changing other settings)
    lowest_loo_error.py  the candidate with the smallest leave-one-out error
    design_rule.py       the design's rule: 'interp' if its leave-one-out error is within thresholds, else 'avg'

Interface:  name: str
            choose(scores: {mode name: LeaveOneOutScore}) -> mode name

The scores of every mode are computed and kept with the calibration whichever selector is used, so another
selector can be tried afterwards without calibrating again (MultiPoseCalibration.with_config).
"""

from calibrated_kabsch.core.calibration.multi_pose.selectors.design_rule import DesignRuleSelector
from calibrated_kabsch.core.calibration.multi_pose.selectors.fixed import FixedSelector
from calibrated_kabsch.core.calibration.multi_pose.selectors.lowest_loo_error import LowestLooErrorSelector

__all__ = ['DesignRuleSelector', 'FixedSelector', 'LowestLooErrorSelector']
