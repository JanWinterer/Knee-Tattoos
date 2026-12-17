"""The learned post-Kabsch correction (MASTER_PLAN 1 and 4): B_hat = K @ se3_exp(f(x)).

    se3.py   twists <-> rigid transforms (se3_exp, se3_log)

Part of core: it never sees ground truth. Training targets come from calibrated_kabsch.learning.
"""
