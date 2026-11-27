"""Scene features computable before scanning: host, block and geometry only, no defects, no inclusions.

Useful to describe or stratify a generated set, for example by the share of rays the block nearly stops.
"""

from __future__ import annotations

import numpy as np

from .baselines import RADIUS, prior_scene, prior_units, tilted_circle
from .core.meshhost import field
from .core.planning import geometric_quality, point_transmission, saturate
from .core.scene import Scene

N_CIRCLE = 72
SID, SDD, NPIX, PIX = 500.0, 900.0, 256, 0.5


def _circle(n: int = N_CIRCLE) -> np.ndarray:
    th = 2 * np.pi * np.arange(n) / n
    return RADIUS * np.column_stack([np.cos(th), np.sin(th), np.zeros(n)])


def truncated_fraction(V: np.ndarray, sources: np.ndarray) -> float:
    """Mean share of host vertices whose projection misses the detector."""
    half = NPIX * PIX / 2
    out = []
    for s in sources:
        n = -s / np.linalg.norm(s)
        u = np.cross([0.0, 0.0, 1.0], n); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        d = V - s
        depth = d @ n
        pu, pv = SDD * (d @ u) / depth, SDD * (d @ v) / depth
        out.append(np.mean((np.abs(pu) > half) | (np.abs(pv) > half)))
    return float(np.mean(out))


def path_lengths(problem: dict, sources: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Chord length through the host of the ray from each source through each point (mm)."""
    h = problem["scene"]["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    R, c = np.asarray(h["rotation_matrix"], float), np.asarray(h["center"], float)
    out = np.empty((len(points), len(sources)))
    for i, p in enumerate(points):
        for j, s in enumerate(sources):
            d = (p - s) / np.linalg.norm(p - s)
            iv = f.intervals((s - c) @ R, d @ R)
            out[i, j] = sum(b - a for a, b in iv)
    return out


def features(problem: dict, emax: float = 35.0) -> dict:
    sc = Scene.from_dict(prior_scene(problem))
    units = prior_units(problem, problem["seed"])
    circ, tilt = _circle(), tilted_circle(problem, N_CIRCLE, emax)
    T = point_transmission(sc, units.points, circ)
    q = geometric_quality(units, circ) * np.sqrt(T[units.point_index])
    qt = geometric_quality(units, tilt) * np.sqrt(point_transmission(sc, units.points, tilt)[units.point_index])
    n = units.n_defect
    w_d, w_c = units.weights[:n], units.weights[n:]
    tuy_c = float(w_c @ saturate(q[n:].sum(1), units.tau[n:]) / w_c.sum())
    prior_c = float(w_d @ saturate(q[:n].sum(1), units.tau[:n]) / w_d.sum())
    prior_t = float(w_d @ saturate(qt[:n].sum(1), units.tau[:n]) / w_d.sum())
    h = problem["scene"]["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    V = f.vertices @ np.asarray(h["rotation_matrix"]).T + np.asarray(h["center"])
    L = path_lengths(problem, circ[::4], units.points[:n])
    ev = np.sort(np.linalg.eigvalsh(np.cov((V - V.mean(0)).T)))
    return {"tuy_deficit_circle": 1.0 - tuy_c, "share_rays_T_below_0.05": float(np.mean(T < 0.05)),
            "truncated_fraction_circle": truncated_fraction(V, circ[::4]),
            "path_max_mm": float(L.max()), "path_median_mm": float(np.median(L)),
            "prior_coverage_deficit_circle": prior_t - prior_c, "host_volume_mm3": float(f.volume_mm3),
            "extent_over_fov": float(np.ptp(V[:, :2], axis=0).max() / (NPIX * PIX * SID / SDD)),
            "flatness": float(np.sqrt(ev[0] / ev[2]))}
