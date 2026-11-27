from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-12

Interval = tuple[float, float]


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < EPS:
        raise ValueError("Cannot normalize a near-zero vector.")
    return vector / norm


@dataclass(frozen=True)
class Ray:
    origin: np.ndarray
    direction: np.ndarray

    @classmethod
    def through(cls, origin: np.ndarray, target: np.ndarray) -> "Ray":
        return cls(np.asarray(origin, dtype=float), unit(np.asarray(target, dtype=float) - origin))


def ray_interval_sphere(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> Interval | None:
    """Parameter interval [t_enter, t_exit] where the ray is inside the sphere."""
    oc = origin - center
    b = 2.0 * float(np.dot(direction, oc))
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - 4.0 * c
    if disc <= 0.0:
        return None
    root = float(np.sqrt(disc))
    return ((-b - root) / 2.0, (-b + root) / 2.0)


def ray_interval_box(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    rotation: np.ndarray | None = None,
) -> Interval | None:
    """Parameter interval where the ray is inside an oriented box (slab method)."""
    if rotation is None:
        rotation = np.eye(3)
    local_origin = rotation.T @ (origin - center)
    local_direction = rotation.T @ direction
    half = np.asarray(size, dtype=float) / 2.0

    t_min = -np.inf
    t_max = np.inf
    for axis in range(3):
        d = float(local_direction[axis])
        o = float(local_origin[axis])
        if abs(d) < EPS:
            if o < -half[axis] or o > half[axis]:
                return None
            continue
        t1 = (-half[axis] - o) / d
        t2 = (half[axis] - o) / d
        near, far = min(t1, t2), max(t1, t2)
        t_min = max(t_min, near)
        t_max = min(t_max, far)
        if t_max <= t_min:
            return None
    return (float(t_min), float(t_max))


def ray_interval_cylinder(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
    height: float,
    rotation: np.ndarray | None = None,
) -> Interval | None:
    """Parameter interval for a finite cylinder whose axis is the local z axis."""
    if rotation is None:
        rotation = np.eye(3)
    o = rotation.T @ (origin - center)
    d = rotation.T @ direction

    a = float(d[0] * d[0] + d[1] * d[1])
    if a < EPS:
        if float(o[0] * o[0] + o[1] * o[1]) > radius * radius:
            return None
        radial: Interval = (-np.inf, np.inf)
    else:
        b = 2.0 * float(o[0] * d[0] + o[1] * d[1])
        c = float(o[0] * o[0] + o[1] * o[1] - radius * radius)
        disc = b * b - 4.0 * a * c
        if disc <= 0.0:
            return None
        root = float(np.sqrt(disc))
        radial = ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))

    half_height = height / 2.0
    dz = float(d[2])
    oz = float(o[2])
    if abs(dz) < EPS:
        if abs(oz) > half_height:
            return None
        axial: Interval = (-np.inf, np.inf)
    else:
        t1 = (-half_height - oz) / dz
        t2 = (half_height - oz) / dz
        axial = (min(t1, t2), max(t1, t2))

    t_min = max(radial[0], axial[0])
    t_max = min(radial[1], axial[1])
    if t_max <= t_min:
        return None
    return (float(t_min), float(t_max))


def _forward_length(interval: Interval | None) -> float:
    if interval is None:
        return 0.0
    t_min, t_max = interval
    lo = max(t_min, 0.0)
    hi = max(t_max, 0.0)
    return max(0.0, hi - lo)


def ray_segment_length_in_sphere(origin: np.ndarray, direction: np.ndarray, center: np.ndarray, radius: float) -> float:
    return _forward_length(ray_interval_sphere(origin, direction, center, radius))


def ray_segment_length_in_box(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    rotation: np.ndarray | None = None,
) -> float:
    return _forward_length(ray_interval_box(origin, direction, center, size, rotation))


def ray_segment_length_in_cylinder(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
    height: float,
    rotation: np.ndarray | None = None,
) -> float:
    return _forward_length(ray_interval_cylinder(origin, direction, center, radius, height, rotation))


def euler_rotation_xyz(degrees: np.ndarray | list[float] | tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(np.asarray(degrees, dtype=float))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return rot_z @ rot_y @ rot_x


def rotation_from_normal(normal: np.ndarray, tangent: np.ndarray | None = None) -> np.ndarray:
    """Rotation whose local z axis is ``normal`` and local x axis is ``tangent``.

    Without an explicit tangent the in-plane axes are an arbitrary basis, which makes
    a planar feature's extents point in unpredictable directions -- always pass one
    when the in-plane orientation matters.
    """
    z_axis = unit(np.asarray(normal, dtype=float))
    if tangent is None:
        helper = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = unit(np.cross(helper, z_axis))
    else:
        candidate = np.asarray(tangent, dtype=float)
        projected = candidate - np.dot(candidate, z_axis) * z_axis
        if float(np.linalg.norm(projected)) < 1e-9:
            raise ValueError("tangent must not be parallel to normal.")
        x_axis = unit(projected)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def fibonacci_sphere(n: int, radius: float) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive.")
    points = []
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (2.0 * i / max(1, n - 1))
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        points.append([np.cos(theta) * r * radius, y * radius, np.sin(theta) * r * radius])
    return np.asarray(points, dtype=float)
