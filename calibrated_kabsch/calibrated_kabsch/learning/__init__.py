"""Training side of the learned correction: it sees ground truth, core/correction/ never does.

targets.py          y = se3_log(inv(K) @ B_true) per frame and segment, K the Kabsch bone pose
features.py         first-pass flexion (M8b; M9 adds the hip and body features)
fit_population.py   per-body ridge fits, Ledoit-Wolf covariance, residual noise -> the population prior
preview.py          the learning slice (M8b): fit, fine-tune on holds, apply offline, write the numbers
fit_model.py        row A on one dataset as a FittedCorrection to save (M10); CLI: python -m calibrated_kabsch.learning fit
"""
