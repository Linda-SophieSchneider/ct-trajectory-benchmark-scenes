from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib
import json

import numpy as np

from .defects import expand_spec
from .geometry import EPS, euler_rotation_xyz
from .materials import material_mu


_INF = float("inf")


def _seed_from_name(name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


@dataclass(frozen=True)
class MaterialShape:
    name: str
    kind: str
    center: np.ndarray
    mu: float
    material: str | None = None
    size: np.ndarray | None = None
    radius: float | None = None
    height: float | None = None
    rotation: np.ndarray | None = None
    priority: float = 0.0
    mesh_file: str | None = None
    mesh_scale: float | None = None

    def __post_init__(self) -> None:
        # Scalar caches for the ray hot path: numpy array ops on 3 components cost an
        # order of magnitude more than plain float arithmetic, and trace_ray calls this
        # once per shape per ray.
        rotation = self.rotation if self.rotation is not None else np.eye(3)
        object.__setattr__(self, "_rot_t", tuple(float(v) for v in np.asarray(rotation, dtype=float).T.ravel()))
        object.__setattr__(self, "_c", tuple(float(v) for v in self.center))
        object.__setattr__(
            self, "_half", tuple(float(v) * 0.5 for v in self.size) if self.size is not None else None
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], priority: float | None = None) -> "MaterialShape":
        if "rotation_matrix" in data:
            rotation = np.asarray(data["rotation_matrix"], dtype=float)
        else:
            rotation = euler_rotation_xyz(data.get("rotation_deg", [0, 0, 0]))
        return cls(
            name=data["name"],
            kind=data["kind"],
            center=np.asarray(data.get("center", [0, 0, 0]), dtype=float),
            mu=float(data.get("mu", material_mu(data.get("material"), 0.0))),
            material=data.get("material"),
            size=np.asarray(data["size"], dtype=float) if "size" in data else None,
            radius=float(data["radius"]) if "radius" in data else None,
            height=float(data["height"]) if "height" in data else None,
            rotation=rotation,
            priority=float(data["priority"]) if "priority" in data else float(priority or 0.0),
            mesh_file=data.get("mesh_file"),
            mesh_scale=float(data["mesh_scale"]) if "mesh_scale" in data else None,
        )

    def mesh_field(self):
        """The cached signed distance field of a ``mesh`` shape (local frame)."""
        if self.kind != "mesh" or self.mesh_file is None:
            raise ValueError(f"Shape {self.name!r} is not a mesh shape.")
        from .meshhost import field

        return field(self.mesh_file, float(self.mesh_scale or 1.0))

    def ray_intervals(self, origin, direction) -> list[tuple[float, float]]:
        """All parameter intervals inside the shape; several for a non-convex mesh."""
        if self.kind == "mesh":
            ox, oy, oz, dx, dy, dz = self._to_local(origin, direction)
            return self.mesh_field().intervals((ox, oy, oz), (dx, dy, dz))
        interval = self.ray_interval(origin, direction)
        return [] if interval is None else [interval]

    def _to_local(self, origin, direction) -> tuple[float, float, float, float, float, float]:
        r = self._rot_t
        c = self._c
        px = origin[0] - c[0]
        py = origin[1] - c[1]
        pz = origin[2] - c[2]
        dx, dy, dz = direction[0], direction[1], direction[2]
        return (
            r[0] * px + r[1] * py + r[2] * pz,
            r[3] * px + r[4] * py + r[5] * pz,
            r[6] * px + r[7] * py + r[8] * pz,
            r[0] * dx + r[1] * dy + r[2] * dz,
            r[3] * dx + r[4] * dy + r[5] * dz,
            r[6] * dx + r[7] * dy + r[8] * dz,
        )

    def ray_interval(self, origin, direction) -> tuple[float, float] | None:
        """Parameter interval [t_enter, t_exit] where the ray is inside this shape.

        ``origin`` and ``direction`` may be arrays or plain float triples; the latter
        is markedly faster and is what ``csg.trace_ray`` passes.
        """
        kind = self.kind
        if kind == "sphere":
            if self.radius is None:
                raise ValueError(f"Sphere shape {self.name!r} is missing radius.")
            c = self._c
            ox = origin[0] - c[0]
            oy = origin[1] - c[1]
            oz = origin[2] - c[2]
            b = 2.0 * (direction[0] * ox + direction[1] * oy + direction[2] * oz)
            cc = ox * ox + oy * oy + oz * oz - self.radius * self.radius
            disc = b * b - 4.0 * cc
            if disc <= 0.0:
                return None
            root = disc**0.5
            return ((-b - root) * 0.5, (-b + root) * 0.5)

        ox, oy, oz, dx, dy, dz = self._to_local(origin, direction)

        if kind == "box":
            half = self._half
            if half is None:
                raise ValueError(f"Box shape {self.name!r} is missing size.")
            t_min = -_INF
            t_max = _INF
            for o, d, h in ((ox, dx, half[0]), (oy, dy, half[1]), (oz, dz, half[2])):
                if -EPS < d < EPS:
                    if o < -h or o > h:
                        return None
                    continue
                inv = 1.0 / d
                t1 = (-h - o) * inv
                t2 = (h - o) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_min:
                    t_min = t1
                if t2 < t_max:
                    t_max = t2
                if t_max <= t_min:
                    return None
            return (t_min, t_max)

        if kind == "mesh":
            spans = self.mesh_field().intervals((ox, oy, oz), (dx, dy, dz))
            return (spans[0][0], spans[-1][1]) if spans else None

        if kind == "cylinder":
            if self.radius is None or self.height is None:
                raise ValueError(f"Cylinder shape {self.name!r} needs radius and height.")
            radius = self.radius
            a = dx * dx + dy * dy
            if a < EPS:
                if ox * ox + oy * oy > radius * radius:
                    return None
                r_lo, r_hi = -_INF, _INF
            else:
                b = 2.0 * (ox * dx + oy * dy)
                cc = ox * ox + oy * oy - radius * radius
                disc = b * b - 4.0 * a * cc
                if disc <= 0.0:
                    return None
                root = disc**0.5
                inv = 0.5 / a
                r_lo = (-b - root) * inv
                r_hi = (-b + root) * inv
            half_height = self.height * 0.5
            if -EPS < dz < EPS:
                if oz < -half_height or oz > half_height:
                    return None
                a_lo, a_hi = -_INF, _INF
            else:
                a_lo = (-half_height - oz) / dz
                a_hi = (half_height - oz) / dz
                if a_lo > a_hi:
                    a_lo, a_hi = a_hi, a_lo
            t_min = r_lo if r_lo > a_lo else a_lo
            t_max = r_hi if r_hi < a_hi else a_hi
            if t_max <= t_min:
                return None
            return (t_min, t_max)

        raise ValueError(f"Unsupported shape kind: {kind}")

    def path_length(self, origin: np.ndarray, direction: np.ndarray) -> float:
        """Unresolved chord length. Use ``csg.trace_ray`` for overlap-correct results."""
        interval = self.ray_interval(origin, direction)
        if interval is None:
            return 0.0
        return max(0.0, max(interval[1], 0.0) - max(interval[0], 0.0))

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Boolean mask for an ``(..., 3)`` array of world points."""
        shifted = np.asarray(points, dtype=float) - self.center
        if self.rotation is not None:
            shifted = shifted @ self.rotation
        if self.kind == "box":
            if self.size is None:
                raise ValueError(f"Box shape {self.name!r} is missing size.")
            return np.all(np.abs(shifted) <= self.size / 2.0, axis=-1)
        if self.kind == "sphere":
            if self.radius is None:
                raise ValueError(f"Sphere shape {self.name!r} is missing radius.")
            return np.sum(shifted**2, axis=-1) <= self.radius**2
        if self.kind == "cylinder":
            if self.radius is None or self.height is None:
                raise ValueError(f"Cylinder shape {self.name!r} needs radius and height.")
            radial = shifted[..., 0] ** 2 + shifted[..., 1] ** 2 <= self.radius**2
            return radial & (np.abs(shifted[..., 2]) <= self.height / 2.0)
        if self.kind == "mesh":
            return self.mesh_field().contains(shifted)
        raise ValueError(f"Unsupported shape kind: {self.kind}")

    def world_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Conservative axis-aligned world bounding box (min, max)."""
        rotation = self.rotation if self.rotation is not None else np.eye(3)
        if self.kind == "box":
            if self.size is None:
                raise ValueError(f"Box shape {self.name!r} is missing size.")
            extent = np.abs(rotation) @ (self.size / 2.0)
        elif self.kind == "sphere":
            if self.radius is None:
                raise ValueError(f"Sphere shape {self.name!r} is missing radius.")
            extent = np.full(3, float(self.radius))
        elif self.kind == "cylinder":
            if self.radius is None or self.height is None:
                raise ValueError(f"Cylinder shape {self.name!r} needs radius and height.")
            axis = rotation[:, 2]
            radial = np.sqrt(np.clip(1.0 - axis**2, 0.0, 1.0))
            extent = np.abs(axis) * (self.height / 2.0) + radial * self.radius
        elif self.kind == "mesh":
            lo, hi = self.mesh_field().bbox()
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            world = corners @ rotation.T
            return self.center + world.min(0), self.center + world.max(0)
        else:
            raise ValueError(f"Unsupported shape kind: {self.kind}")
        return self.center - extent, self.center + extent

    def interior_points(self, count: int) -> np.ndarray:
        """Deterministic points inside the shape, first one being the center."""
        if self.kind == "mesh":
            # the bounding-box centre may lie outside a non-convex part; start from the deepest point
            f = self.mesh_field()
            rng = np.random.default_rng(_seed_from_name(self.name))
            local = [f.deepest_point()]
            if count > 1:
                local.extend(f.sample_interior(count - 1, rng, min_depth=min(0.5, 0.5 * f.max_depth)))
            rotation = self.rotation if self.rotation is not None else np.eye(3)
            return np.asarray([self.center + rotation @ point for point in local], dtype=float)
        if count <= 1:
            return self.center[None, :].copy()
        rng = np.random.default_rng(_seed_from_name(self.name))
        local = [np.zeros(3)]
        while len(local) < count:
            candidate = rng.uniform(-1.0, 1.0, 3)
            if self.kind == "box":
                local.append(candidate * (self.size / 2.0))
            elif self.kind == "sphere":
                if float(np.dot(candidate, candidate)) <= 1.0:
                    local.append(candidate * self.radius)
            elif self.kind == "cylinder":
                if candidate[0] ** 2 + candidate[1] ** 2 <= 1.0:
                    local.append(
                        np.array(
                            [
                                candidate[0] * self.radius,
                                candidate[1] * self.radius,
                                candidate[2] * self.height / 2.0,
                            ]
                        )
                    )
            else:
                raise ValueError(f"Unsupported shape kind: {self.kind}")
        rotation = self.rotation if self.rotation is not None else np.eye(3)
        return np.asarray([self.center + rotation @ point for point in local], dtype=float)


@dataclass(frozen=True)
class ROI:
    name: str
    center: np.ndarray
    radius: float
    priority: float = 1.0
    samples: int = 24

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ROI":
        return cls(
            name=data["name"],
            center=np.asarray(data["center"], dtype=float),
            radius=float(data["radius"]),
            priority=float(data.get("priority", 1.0)),
            samples=int(data.get("samples", 24)),
        )

    def sample_points(self) -> np.ndarray:
        rng = np.random.default_rng(_seed_from_name(self.name))
        points = [self.center]
        while len(points) < self.samples:
            candidate = rng.uniform(-1.0, 1.0, 3)
            if float(np.dot(candidate, candidate)) <= 1.0:
                points.append(self.center + candidate * self.radius)
        return np.asarray(points, dtype=float)


@dataclass(frozen=True)
class Feature:
    """A named defect (crack, pore cluster) tracked for detectability scoring."""

    name: str
    kind: str
    shape_names: tuple[str, ...]
    samples: int = 12
    priority: float = 1.0


@dataclass(frozen=True)
class Scene:
    name: str
    shapes: tuple[MaterialShape, ...]
    rois: tuple[ROI, ...]
    source_radius: float = 300.0
    features: tuple[Feature, ...] = ()

    def shapes_by_name(self) -> dict[str, MaterialShape]:
        return {shape.name: shape for shape in self.shapes}

    def feature_shapes(self, feature: Feature) -> list[MaterialShape]:
        lookup = self.shapes_by_name()
        return [lookup[name] for name in feature.shape_names if name in lookup]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scene":
        primitives: list[dict[str, Any]] = []
        for spec in data.get("shapes", []):
            primitives.extend(expand_spec(spec))

        features: list[Feature] = []
        for spec in data.get("features", []):
            expanded = expand_spec(spec)
            features.append(
                Feature(
                    name=spec["name"],
                    kind=spec.get("kind", "unknown"),
                    shape_names=tuple(item["name"] for item in expanded),
                    samples=int(spec.get("samples", 12)),
                    priority=float(spec.get("priority", 1.0)),
                )
            )
            primitives.extend(expanded)

        shapes = tuple(
            MaterialShape.from_dict(spec, priority=float(index)) for index, spec in enumerate(primitives)
        )
        return cls(
            name=data.get("name", "unnamed_scene"),
            shapes=shapes,
            rois=tuple(ROI.from_dict(item) for item in data.get("rois", [])),
            source_radius=float(data.get("source_radius", 300.0)),
            features=tuple(features),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Scene":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle)["scene"])
