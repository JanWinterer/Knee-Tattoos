"""Training side of the learned correction: it sees ground truth, core/correction/ never does.

targets.py          what the correction must learn: y = se3_log(inv(K) @ B_true) per frame and segment
features.py         what it learns from: the first-pass flexion
holds.py            the patient's holds, holds only, and prior plus holds
folds.py            a loaded dataset, split by body
fit_population.py   spline prior: per-body ridge fits, shrunk covariance, residual noise
residual.py         residual prior: the same fit on what the line through the holds leaves over
tuning.py           how strong the prior should be (inner cross-validation)
noise.py            frame-level noise of the predictive sd
fit_model.py        all of it together: the tuned priors and the model the estimator loads
labels.py           the label every synthetic result carries
"""
