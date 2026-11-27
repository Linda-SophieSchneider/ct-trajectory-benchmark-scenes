"""Triangle-mesh host bodies for scenes (shape kind ``"mesh"``).

A closed triangle mesh is rasterized once, in its local frame, to an occupancy grid by ray parity
along all three axes (majority vote, so a ray that grazes an edge on one axis does not flip a column).
A signed distance field (negative inside) is computed from that grid with Euclidean distance
transforms. Everything else is derived from the field by trilinear interpolation:

* ``contains``: sdf < 0, so the voxelizer sees a smooth surface below the field resolution;
* ``intervals``: sign changes of the sdf along a ray, refined linearly, for ``csg.trace_ray``;
* ``normal``: the normalized sdf gradient, used to orient near-surface defects;
* ``sample_interior``: rejection sampling at a minimum depth.

The local frame is the mesh scaled by ``scale`` and translated so that its bounding-box centre is at
the origin. The mesh's own +z axis is kept, which for 3D-printing models is the build direction.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

DATA = Path(__file__).resolve().parents[1] / "data"   # package data (manifest, attenuation tables)
FIELD_VOXEL = 0.2          # mm, resolution of the occupancy grid and the sdf
PAD = 3                    # voxels of empty margin around the mesh
_GRID_OFFSET = 1e-4 * np.pi  # breaks exact edge and vertex hits of the parity rays


def cache_dir() -> Path:
    """Where meshes live: ``$CTSCENES_DATA`` or ``~/.cache/ctscenes``."""
    return Path(os.environ.get("CTSCENES_DATA", Path.home() / ".cache" / "ctscenes")).expanduser()


def resolve(path: str) -> Path:
    """Relative mesh paths are taken from :func:`cache_dir`; a missing Thingi10K mesh is downloaded once and
    checked against the SHA-256 in the manifest."""
    p = Path(path)
    if p.is_absolute():
        return p
    full = cache_dir() / p
    if not full.exists() and p.parts[0] == "thingi10k":
        from ..meshes import fetch

        fetch(int(p.stem))
    return full


def load_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(resolve(path), allow_pickle=False) as data:
        return np.asarray(data["vertices"], float), np.asarray(data["facets"], np.int64)


def _parity_axis(tri: np.ndarray, axis: int, lo: np.ndarray, shape: tuple[int, int, int], h: float):
    """Occupancy from rays along ``axis`` through voxel centres; also a mask of columns with even hits."""
    a, b = [i for i in range(3) if i != axis]
    P = tri[:, :, [a, b]]                               # (F, 3, 2) projected triangles
    Z = tri[:, :, axis]
    na, nb, nz = shape[a], shape[b], shape[axis]
    ca0 = lo[a] + (0.5 + _GRID_OFFSET) * h               # centre coordinate of column 0
    cb0 = lo[b] + (0.5 + np.sqrt(2) * _GRID_OFFSET) * h
    i0 = np.clip(np.ceil((P[:, :, 0].min(1) - ca0) / h), 0, na).astype(np.int64)
    i1 = np.clip(np.floor((P[:, :, 0].max(1) - ca0) / h), -1, na - 1).astype(np.int64)
    j0 = np.clip(np.ceil((P[:, :, 1].min(1) - cb0) / h), 0, nb).astype(np.int64)
    j1 = np.clip(np.floor((P[:, :, 1].max(1) - cb0) / h), -1, nb - 1).astype(np.int64)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    keep = cnt > 0
    t_idx = np.repeat(np.nonzero(keep)[0], cnt[keep])
    if len(t_idx) == 0:
        return np.zeros(shape, bool), np.ones((na, nb), bool)
    start = np.repeat(np.cumsum(cnt[keep]) - cnt[keep], cnt[keep])
    local = np.arange(len(t_idx)) - start
    nj_t = nj[t_idx]
    ii = i0[t_idx] + local // nj_t
    jj = j0[t_idx] + local % nj_t
    x = ca0 + ii * h
    y = cb0 + jj * h
    p0, p1, p2 = P[t_idx, 0], P[t_idx, 1], P[t_idx, 2]
    d = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    ok = np.abs(d) > 1e-14
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = ((x - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (y - p0[:, 1])) / d
        w2 = ((p1[:, 0] - p0[:, 0]) * (y - p0[:, 1]) - (x - p0[:, 0]) * (p1[:, 1] - p0[:, 1])) / d
        w0 = 1.0 - w1 - w2
    inside = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    t_idx, ii, jj, w0, w1, w2 = t_idx[inside], ii[inside], jj[inside], w0[inside], w1[inside], w2[inside]
    z = w0 * Z[t_idx, 0] + w1 * Z[t_idx, 1] + w2 * Z[t_idx, 2]
    col = ii * nb + jj
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    counts = np.bincount(col, minlength=na * nb)
    valid = (counts % 2 == 0).reshape(na, nb)
    # pair consecutive hits within each column: rank of each hit inside its column
    first = np.cumsum(counts) - counts
    rank = np.arange(len(col)) - first[col]
    good = valid.ravel()[col]
    enter = good & (rank % 2 == 0)
    k_in = np.clip(np.ceil((z[enter] - lo[axis]) / h - 0.5), 0, nz).astype(np.int64)
    k_out = np.clip(np.floor((z[np.nonzero(enter)[0] + 1] - lo[axis]) / h - 0.5) + 1, 0, nz).astype(np.int64)
    diff = np.zeros((na * nb, nz + 1), np.int32)
    c_in = col[enter]
    np.add.at(diff, (c_in, k_in), 1)
    np.add.at(diff, (c_in, k_out), -1)
    occ = np.cumsum(diff[:, :nz], axis=1) > 0
    occ = occ.reshape(na, nb, nz)
    # back to (x, y, z) index order
    perm = np.argsort([a, b, axis])
    return np.transpose(occ, perm), valid


class MeshField:
    """Occupancy grid and signed distance field of one mesh at one scale, in its local frame."""

    def __init__(self, path: str, scale: float, h: float = FIELD_VOXEL):
        V, F = load_mesh(path)
        V = V * float(scale)
        centre = 0.5 * (V.min(0) + V.max(0))
        V = V - centre
        self.vertices, self.facets, self.h = V, F, float(h)
        self.lo = V.min(0) - PAD * h
        shape = tuple(int(np.ceil(s)) for s in (V.max(0) - V.min(0)) / h + 2 * PAD)
        self.shape = shape
        tri = V[F]
        votes = np.zeros(shape, np.int8)
        n_valid = np.zeros(shape, np.int8)
        for axis in (2, 0, 1):
            occ, valid = _parity_axis(tri, axis, self.lo, shape, h)
            vmask = _broadcast_valid(valid, axis, shape)
            votes += (occ & vmask).astype(np.int8)
            n_valid += vmask.astype(np.int8)
        occ = 2 * votes > n_valid
        self.occupancy = occ
        inside = ndimage.distance_transform_edt(occ) * h
        outside = ndimage.distance_transform_edt(~occ) * h
        # zero level halfway between the last inside and the first outside voxel centre
        self.sdf = np.where(occ, -(inside - 0.5 * h), outside - 0.5 * h).astype(np.float32)
        self.volume_mm3 = float(occ.sum()) * h**3
        self.max_depth = float(-self.sdf.min())

    # ---------------------------------------------------------------- field queries (local frame)
    def _index(self, pts: np.ndarray) -> np.ndarray:
        return ((np.asarray(pts, float) - self.lo) / self.h - 0.5).T

    def sdf_at(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float)
        flat = pts.reshape(-1, 3)
        out = ndimage.map_coordinates(self.sdf, self._index(flat), order=1, mode="constant", cval=10.0)
        return out.reshape(pts.shape[:-1])

    def contains(self, pts: np.ndarray) -> np.ndarray:
        return self.sdf_at(pts) < 0.0

    def normal(self, pts: np.ndarray) -> np.ndarray:
        """Outward unit normal from the sdf gradient (central differences of the interpolated field)."""
        pts = np.atleast_2d(np.asarray(pts, float))
        e = 0.5 * self.h
        g = np.stack([self.sdf_at(pts + e * np.eye(3)[i]) - self.sdf_at(pts - e * np.eye(3)[i]) for i in range(3)], -1)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(0), self.vertices.max(0)

    def intervals(self, origin, direction, step: float | None = None) -> list[tuple[float, float]]:
        """Parameter intervals where the ray ``origin + t * direction`` (unit direction) is inside."""
        o = np.asarray(origin, float)
        d = np.asarray(direction, float)
        lo, hi = self.bbox()
        lo, hi = lo - self.h, hi + self.h
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tmin = np.nanmax(np.where(np.isfinite(t1), np.minimum(t1, t2), -np.inf))
        tmax = np.nanmin(np.where(np.isfinite(t2), np.maximum(t1, t2), np.inf))
        for i in range(3):     # rays parallel to a slab outside it
            if d[i] == 0.0 and not (lo[i] <= o[i] <= hi[i]):
                return []
        if not tmax > tmin:
            return []
        step = step or 0.5 * self.h
        n = int(np.ceil((tmax - tmin) / step)) + 1
        t = np.linspace(tmin, tmax, n)
        s = self.sdf_at(o[None, :] + t[:, None] * d[None, :])
        neg = s < 0
        if not neg.any():
            return []
        change = np.nonzero(neg[1:] != neg[:-1])[0]
        tc = t[change] + (t[change + 1] - t[change]) * s[change] / (s[change] - s[change + 1])
        edges = list(tc)
        if neg[0]:
            edges.insert(0, t[0])
        if neg[-1]:
            edges.append(t[-1])
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]

    def sample_interior(self, count: int, rng: np.random.Generator, min_depth: float = 0.0) -> np.ndarray:
        lo, hi = self.bbox()
        out = []
        tries = 0
        while sum(len(o) for o in out) < count and tries < 200:
            cand = rng.uniform(lo, hi, (max(4 * count, 256), 3))
            out.append(cand[self.sdf_at(cand) < -min_depth])
            tries += 1
        pts = np.concatenate(out) if out else np.zeros((0, 3))
        return pts[:count]

    def deepest_point(self) -> np.ndarray:
        idx = np.unravel_index(int(np.argmin(self.sdf)), self.sdf.shape)
        return self.lo + (np.asarray(idx, float) + 0.5) * self.h


def _broadcast_valid(valid: np.ndarray, axis: int, shape) -> np.ndarray:
    """Expand a per-column validity mask (over the two other axes, in increasing order) to the grid."""
    return np.broadcast_to(np.expand_dims(valid, axis), shape)


@lru_cache(maxsize=16)
def field(path: str, scale: float, h: float = FIELD_VOXEL) -> MeshField:
    return MeshField(path, scale, h)
