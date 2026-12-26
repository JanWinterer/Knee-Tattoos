"""Triangles of a bone surface: what a line meets, the nearest place, and STL files, the usual form of a scanned bone."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from calibrated_kabsch.sim.skin_cover import closest_on_triangles

STL_TRIANGLE = np.dtype([('normal', '<f4', 3), ('corners', '<f4', (3, 3)), ('more', '<u2')])


def hits(start: np.ndarray, directions: np.ndarray, corners: np.ndarray, length: float) -> np.ndarray:
    """(D,) whether the segment from start (3,) or (D, 3) along each direction meets a triangle; corners (F, 3, 3)
    (Moeller-Trumbore)."""
    a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    out = np.zeros(len(directions), dtype=bool)
    for i, (from_, d) in enumerate(zip(np.broadcast_to(start, (len(directions), 3)), directions, strict=True)):
        s = from_ - a
        q, h = np.cross(s, e1), np.cross(d, e2)
        det = np.einsum('ij,ij->i', e1, h)
        ok = np.abs(det) > 1e-14
        f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        u, v = f * np.einsum('ij,ij->i', s, h), f * (q @ d)
        t = f * np.einsum('ij,ij->i', e2, q)
        out[i] = bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < length)))
    return out


def nearest(points: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((N, 3) the nearest place of the surface to each point, (N,) the triangle it lies on)."""
    all_of = np.stack([closest_on_triangles(p[None], corners[None])[0] for p in points])
    face = np.argmin(np.linalg.norm(all_of - points[:, None], axis=2), axis=1)
    return all_of[np.arange(len(points)), face], face


def unit_normals(corners: np.ndarray) -> np.ndarray:
    """(F, 3) the direction across each triangle; its sign follows the order of the corners."""
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def write_stl(path: str | Path, corners: np.ndarray) -> None:
    """(F, 3, 3) corners in m as a binary STL in mm."""
    out = np.zeros(len(corners), dtype=STL_TRIANGLE)
    out['normal'], out['corners'] = unit_normals(corners), 1000.0 * corners
    Path(path).write_bytes(bytes(80) + np.uint32(len(corners)).tobytes() + out.tobytes())


def read_stl(path: str | Path, unit_m: float = 0.001) -> np.ndarray:
    """(F, 3, 3) corners in m of a binary STL whose numbers are in unit_m."""
    data = Path(path).read_bytes()
    count = int(np.frombuffer(data[80:84], '<u4')[0]) if len(data) >= 84 else -1
    if len(data) != 84 + count * STL_TRIANGLE.itemsize:
        raise ValueError(f'{Path(path).name} is not a binary STL file')
    return unit_m * np.frombuffer(data[84:], STL_TRIANGLE)['corners'].astype(float)
