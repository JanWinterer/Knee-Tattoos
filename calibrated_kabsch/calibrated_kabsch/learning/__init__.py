"""Training side of the learned correction: it sees ground truth, core/correction/ never does.

targets.py   y = se3_log(inv(K) @ B_true) per frame and segment, K the Kabsch bone pose
"""
