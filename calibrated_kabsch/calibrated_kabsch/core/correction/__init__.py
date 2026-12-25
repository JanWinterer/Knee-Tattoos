"""The learned post-Kabsch correction: B_hat = K @ se3_exp(f(x)).

    se3.py         twists <-> rigid transforms (se3_exp, se3_log)
    basis.py       cubic B-spline in first-pass flexion (FlexionBasis)
    band.py        FlexionBand, the flexion range a correction was fitted on; OUT_OF_FLEX_BAND
    model.py       CorrectionModel: Gaussian coefficients per segment, predict, correct
    posterior.py   fine_tune on calibration holds (Gaussian posterior), flat_prior for the holds-only fit
    piecewise.py   PiecewiseLinearCorrection: holds only, straight lines between the holds
    hip.py         the same with the hip angle as a second input: KneeHipBasis, KneeHipBand, HoldSurface
    residual.py    ResidualPrior, ResidualCorrection: the line through the holds plus a learned residual
    store.py       FittedCorrection, save and load (model.npz and model.json)
    holds.py       Hold (a calibration hold with measured bone poses), order_holds
    calibration.py CorrectionCalibration: the correction in the estimator's second pass, flags, sd

Part of core: it never sees ground truth. Training targets and the population fit come from
calibrated_kabsch.learning.
"""
