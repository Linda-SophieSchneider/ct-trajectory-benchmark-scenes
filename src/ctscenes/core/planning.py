"""A view-set planning model shared by every trajectory optimizer.

The objective has two halves, each a saturated sum over *units*:

    F(S) = sum_u w_u * (1 - exp(-c_u(S) / tau_u)),      c_u(S) = sum_{x in S} q_u(x).

**Defect units** are the members of the scene's defect features. A planar member is served
by a view that grazes it, with quality

    q(x) = exp(-|d . n| * L / w) * sqrt(T(x)),

a grazing ratio turned into a kernel and
weighted by the photon-noise penalty ``sqrt(T)``. ``T`` is the exact transmission of the
ray from ``x`` through the member centre. A pore has no plane: ``q = sqrt(T)``.
``tau = 2``, so a member is well served only by several good views, not by one.

**Completeness units** are (point, plane normal) pairs. The points are interior points of
the first structural shape; the normals are a Fibonacci set fixed in that shape's frame.
They use a soft Tuy kernel,
``exp(-g^2 / 2 sigma^2)`` with ``g = n . d``, times ``sqrt(T)``, and ``tau = 1``.

Each half carries weight 1/2. Inside the defect half the weight averages over features
first and then over members. Inside the completeness half it is uniform. F lies in [0, 1].
It is monotone and submodular (a nonnegative sum of concave functions of modular counts),
so greedy selection has the (1 - 1/e) guarantee under a cardinality constraint.

**Worst-member objective** (``objective="worst_member"``): only the
defect units count, and the value is the worst one,

    F_wm(S) = min_m (1 - exp(-c_m(S) / tau_m)).

It is monotone but not submodular, so greedy carries no guarantee.

Every trajectory is a plain set of source positions; there is no path, ordering or
collision model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .csg import trace_ray
from .geometry import fibonacci_sphere
from .scene import Scene

ISOTROPIC, GRAZING, TUY = 0, 1, 2
DEFECT_TAU = 2.0
TUY_TAU = 1.0
TUY_DELTA_GAMMA_DEG = 15.0
TUY_EPSILON = 0.01
COMPLETENESS_POINTS = 8
COMPLETENESS_NORMALS = 48
DEFECT_SHARE = 0.5
OBJECTIVES = ("saturated", "worst_member")


@dataclass(frozen=True)
class Member:
    """One primitive of a defect feature."""

    name: str
    feature: str
    center: np.ndarray
    normal: np.ndarray | None
    aspect: float
    """``L / w`` for a planar member, 0 for a pore."""


def extract_members(scene: Scene) -> list[Member]:
    """Planar boxes and spherical pores of every feature, in feature order.

    Width and extent follow :func:`feature_grazing_ratio`: ``w = size.min()``,
    ``L = size.max()``, normal = the box's local z axis.
    """
    members: list[Member] = []
    for feature in scene.features:
        for shape in scene.feature_shapes(feature):
            if shape.kind == "box":
                size = np.asarray(shape.size, dtype=float)
                normal = np.asarray(shape.rotation, dtype=float)[:, 2]
                members.append(Member(shape.name, feature.name, np.asarray(shape.center, float),
                                      normal / float(np.linalg.norm(normal)), float(size.max() / size.min())))
            elif shape.kind == "sphere":
                members.append(Member(shape.name, feature.name, np.asarray(shape.center, float), None, 0.0))
    return members


@dataclass(frozen=True)
class Units:
    points: np.ndarray        # (P, 3) unique ray end points (transmission is per point)
    point_index: np.ndarray   # (U,) which point each unit uses
    normals: np.ndarray       # (U, 3); zeros for isotropic units
    kind: np.ndarray          # (U,) ISOTROPIC / GRAZING / TUY
    aspect: np.ndarray        # (U,) L / w for grazing units
    tau: np.ndarray           # (U,)
    weights: np.ndarray       # (U,), sums to 1
    n_defect: int             # the first n_defect units are defect members


def build_units(scene: Scene) -> Units:
    members = extract_members(scene)
    points, index, normals, kind, aspect, tau, weights = [], [], [], [], [], [], []
    features = list(dict.fromkeys(m.feature for m in members))
    counts = {f: sum(1 for m in members if m.feature == f) for f in features}
    completeness_share = 1.0 if not members else 1.0 - DEFECT_SHARE
    for m in members:
        index.append(len(points))
        points.append(m.center)
        normals.append(np.zeros(3) if m.normal is None else m.normal)
        kind.append(ISOTROPIC if m.normal is None else GRAZING)
        aspect.append(m.aspect)
        tau.append(DEFECT_TAU)
        weights.append(DEFECT_SHARE / (len(features) * counts[m.feature]))

    host = scene.shapes[0]
    frame = host.rotation if host.rotation is not None else np.eye(3)
    plane_normals = fibonacci_sphere(2 * COMPLETENESS_NORMALS, 1.0)
    plane_normals = plane_normals[plane_normals[:, 2] > 0][:COMPLETENESS_NORMALS] @ np.asarray(frame).T
    n_units = COMPLETENESS_POINTS * len(plane_normals)
    for point in host.interior_points(COMPLETENESS_POINTS):
        p_index = len(points)
        points.append(point)
        for normal in plane_normals:
            index.append(p_index)
            normals.append(normal)
            kind.append(TUY)
            aspect.append(0.0)
            tau.append(TUY_TAU)
            weights.append(completeness_share / n_units)
    return Units(np.asarray(points), np.asarray(index), np.asarray(normals), np.asarray(kind),
                 np.asarray(aspect), np.asarray(tau), np.asarray(weights), len(members))


def _tuy_sigma() -> float:
    return float(np.sin(np.deg2rad(TUY_DELTA_GAMMA_DEG))) / float(np.sqrt(2.0 * np.log(1.0 / TUY_EPSILON)))


def geometric_quality(units: Units, sources: np.ndarray) -> np.ndarray:
    """Angular kernel of every unit for every source, ``(U, N)``."""
    sources = np.atleast_2d(np.asarray(sources, dtype=float))
    rays = units.points[:, None, :] - sources[None, :, :]
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    g = np.einsum("unk,uk->un", rays[units.point_index], units.normals)
    out = np.ones_like(g)
    grazing = units.kind == GRAZING
    out[grazing] = np.exp(-np.abs(g[grazing]) * units.aspect[grazing, None])
    tuy = units.kind == TUY
    sigma = _tuy_sigma()
    out[tuy] = np.exp(-(g[tuy] ** 2) / (2.0 * sigma**2))
    return out


def grazing_quality(members: list[Member], sources: np.ndarray) -> np.ndarray:
    """``exp(-s)`` for every member and source, ``(M, N)`` (pores give 1)."""
    sources = np.atleast_2d(np.asarray(sources, dtype=float))
    out = np.ones((len(members), len(sources)), dtype=float)
    for row, member in enumerate(members):
        if member.normal is None:
            continue
        rays = member.center[None, :] - sources
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        out[row] = np.exp(-np.abs(rays @ member.normal) * member.aspect)
    return out


def point_transmission(scene: Scene, points: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Exact transmission of the ray from each source through each point, ``(P, N)``."""
    sources = np.atleast_2d(np.asarray(sources, dtype=float))
    shapes = list(scene.shapes)
    out = np.empty((len(points), len(sources)), dtype=float)
    for row, point in enumerate(points):
        for col, source in enumerate(sources):
            direction = point - source
            out[row, col] = trace_ray(shapes, source, direction / float(np.linalg.norm(direction))).transmission
    return out


def saturate(counts: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(-counts / (tau if counts.ndim == 1 else tau[:, None]))


def value_matrix(counts: np.ndarray, units: Units, objective: str = "saturated") -> np.ndarray:
    """Objective value of every column of a ``(U, N)`` count matrix, ``(N,)``."""
    if objective == "saturated":
        return units.weights @ saturate(counts, units.tau)
    if objective == "worst_member":
        n = units.n_defect
        if n == 0:
            raise ValueError("the worst-member objective needs at least one defect member")
        return saturate(counts[:n], units.tau[:n]).min(axis=0)
    raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")


def value_of_counts(counts: np.ndarray, units: Units, objective: str = "saturated") -> float:
    return float(value_matrix(np.asarray(counts, dtype=float)[:, None], units, objective)[0])


def evaluate_view_set(scene: Scene, sources: np.ndarray, objective: str = "saturated") -> float:
    """Exact ``F`` of a view set in ``scene`` (fresh ray tracing, no pool)."""
    units = build_units(scene)
    sources = np.atleast_2d(np.asarray(sources, dtype=float))
    T = point_transmission(scene, units.points, sources)
    q = geometric_quality(units, sources) * np.sqrt(T[units.point_index])
    return value_of_counts(q.sum(axis=1), units, objective)


def band_pool(n: int, radius: float, elevation_max_deg: float) -> np.ndarray:
    """Equal-area Fibonacci sampling of the band ``|elevation| <= elevation_max_deg``.

    Every point has a distinct elevation, so the pool resolves elevation far more finely
    than its nominal angular spacing.
    """
    limit = float(np.sin(np.deg2rad(elevation_max_deg)))
    golden = np.pi * (3.0 - np.sqrt(5.0))
    i = np.arange(n, dtype=float)
    sin_e = -limit + 2.0 * limit * (i + 0.5) / n
    cos_e = np.sqrt(1.0 - sin_e**2)
    phi = golden * i
    return radius * np.column_stack([cos_e * np.cos(phi), cos_e * np.sin(phi), sin_e])


def sources_from_angles(phi: np.ndarray, elevation: np.ndarray, radius: float) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    elevation = np.asarray(elevation, dtype=float)
    return radius * np.column_stack(
        [np.cos(elevation) * np.cos(phi), np.cos(elevation) * np.sin(phi), np.sin(elevation)]
    )


class PlanningModel:
    """Pool-discretized planning model for one scene.

    Pool-based optimizers use the exact pool qualities ``Q`` (``U x pool``). Off-pool
    trajectories (parametric families, continuous refinement) use the exact angular kernel
    and the transmission of the nearest pool direction: attenuation varies smoothly with
    direction, the angular kernel is the sharp part, so only the latter is computed exactly.
    """

    def __init__(self, scene: Scene, pool_size: int = 1500, radius: float = 500.0,
                 elevation_max_deg: float = 40.0, objective: str = "saturated") -> None:
        if objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {objective!r}; expected one of {OBJECTIVES}")
        self.scene = scene
        self.objective = objective
        self.radius = float(radius)
        self.elevation_max_deg = float(elevation_max_deg)
        self.units = build_units(scene)
        self.members = extract_members(scene)
        self.weights = self.units.weights
        self.tau = self.units.tau
        self.pool = band_pool(pool_size, radius, elevation_max_deg)
        self._pool_dirs = self.pool / np.linalg.norm(self.pool, axis=1, keepdims=True)
        self.sqrt_point_transmission = np.sqrt(point_transmission(scene, self.units.points, self.pool))
        self.Q = geometric_quality(self.units, self.pool) * self.sqrt_point_transmission[self.units.point_index]
        self.evaluations = 0

    def value_counts(self, counts: np.ndarray) -> float:
        return value_of_counts(counts, self.units, self.objective)

    def value_matrix(self, counts: np.ndarray) -> np.ndarray:
        """Values of many candidate count vectors at once (columns of ``counts``)."""
        return value_matrix(counts, self.units, self.objective)

    def value_indices(self, indices) -> float:
        self.evaluations += 1
        return self.value_counts(self.Q[:, np.asarray(indices, dtype=int)].sum(axis=1))

    def nearest_pool(self, sources: np.ndarray) -> np.ndarray:
        dirs = np.atleast_2d(np.asarray(sources, dtype=float))
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        return np.argmax(dirs @ self._pool_dirs.T, axis=1)

    def quality_offpool(self, sources: np.ndarray) -> np.ndarray:
        sources = np.atleast_2d(np.asarray(sources, dtype=float))
        T = self.sqrt_point_transmission[:, self.nearest_pool(sources)]
        return geometric_quality(self.units, sources) * T[self.units.point_index]

    def value_sources(self, sources: np.ndarray) -> float:
        self.evaluations += 1
        return self.value_counts(self.quality_offpool(sources).sum(axis=1))

    def defect_value_indices(self, indices) -> float:
        """The defect half alone, rescaled to [0, 1] (diagnostic)."""
        n = self.units.n_defect
        if n == 0:
            return float("nan")
        counts = self.Q[:n, np.asarray(indices, dtype=int)].sum(axis=1)
        return float(self.weights[:n] @ saturate(counts, self.tau[:n]) / self.weights[:n].sum())
