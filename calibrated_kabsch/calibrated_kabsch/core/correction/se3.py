"""Exponential and logarithm maps between rigid transforms (SE(3)) and twists (se(3)).

A twist xi has 6 numbers, (omega, rho): omega (3,) is the rotation vector in rad, rho (3,) the translation part
in m. se3_exp(xi) is the transform [[R, V @ rho], [0, 1]], with

    R = I + A W + B W^2,   V = I + B W + C W^2,   W = hat(omega), th = |omega|,
    A = sin(th) / th,      B = (1 - cos(th)) / th^2,      C = (th - sin(th)) / th^3.

For a pure translation rho is the translation; for small rotations rho is close to it. Below SMALL_RAD the
coefficients use their Taylor series. se3_log takes omega from scipy (through quaternions, stable up to and
at th = pi) and rho = inv(V) @ t. The learned correction (MASTER_PLAN 1) lives in this space:
B_hat = K @ se3_exp(y).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

SMALL_RAD = 1e-4  # below this rotation angle the coefficients use their Taylor series (error ~ th^6)


def hat(omega: np.ndarray) -> np.ndarray:
    """(..., 3) vectors -> (..., 3, 3) skew matrices, hat(a) @ b = cross(a, b)."""
    omega = np.asarray(omega, dtype=float)
    x, y, z = omega[..., 0], omega[..., 1], omega[..., 2]
    zero = np.zeros_like(x)
    return np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)


def _coefficients(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A, B, C of the module docstring for rotation angles theta (rad), any shape."""
    small = theta < SMALL_RAD
    th = np.where(small, 1.0, theta)  # no division by ~0 in the branch that is not used
    th2 = theta * theta
    a = np.where(small, 1.0 - th2 / 6.0 + th2 * th2 / 120.0, np.sin(th) / th)
    # 2 sin^2(th / 2) is 1 - cos(th) without the cancellation, which would cost ~1e-8 of B just above SMALL_RAD
    b = np.where(small, 0.5 - th2 / 24.0 + th2 * th2 / 720.0, 2.0 * np.sin(th / 2.0) ** 2 / (th * th))
    c = np.where(small, 1.0 / 6.0 - th2 / 120.0 + th2 * th2 / 5040.0, (th - np.sin(th)) / (th * th * th))
    return a, b, c


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Twists (..., 6), (rotation vector rad, translation part m) -> rigid transforms (..., 4, 4)."""
    xi = np.asarray(xi, dtype=float)
    omega, rho = xi[..., :3], xi[..., 3:]
    a, b, c = _coefficients(np.linalg.norm(omega, axis=-1))
    W = hat(omega)
    W2 = W @ W
    eye = np.eye(3)
    R = eye + a[..., None, None] * W + b[..., None, None] * W2
    V = eye + b[..., None, None] * W + c[..., None, None] * W2
    out = np.zeros(xi.shape[:-1] + (4, 4))
    out[..., :3, :3] = R
    out[..., :3, 3] = np.einsum('...ij,...j->...i', V, rho)
    out[..., 3, 3] = 1.0
    return out


def se3_log(T: np.ndarray) -> np.ndarray:
    """Rigid transforms (..., 4, 4) -> twists (..., 6), rotation angle in [0, pi]. A transform with a
    non-finite entry gives NaN."""
    T = np.asarray(T, dtype=float)
    shape = T.shape[:-2]
    flat = T.reshape(-1, 4, 4)
    out = np.full((len(flat), 6), np.nan)
    ok = np.isfinite(flat).all(axis=(1, 2))
    if ok.any():
        omega = Rotation.from_matrix(flat[ok, :3, :3]).as_rotvec()
        theta = np.linalg.norm(omega, axis=-1)
        small = theta < SMALL_RAD
        th = np.where(small, 1.0, theta)  # no division by ~0 in the branch that is not used
        th2 = th * th
        # inv(V) = I - W / 2 + D W^2, D = (1 - A / (2 B)) / th^2 = (1 - (th / 2) cot(th / 2)) / th^2: the cot form
        # avoids dividing two rounded coefficients whose ratio differs from 1 by only th^2 / 12
        half = th / 2.0
        d = np.where(small, 1.0 / 12.0 + theta**2 / 720.0 + theta**4 / 30240.0, (1.0 - half / np.tan(half)) / th2)
        W = hat(omega)
        V_inv = np.eye(3) - 0.5 * W + d[:, None, None] * (W @ W)
        out[ok, :3] = omega
        out[ok, 3:] = np.einsum('nij,nj->ni', V_inv, flat[ok, :3, 3])
    return out.reshape(shape + (6,))
