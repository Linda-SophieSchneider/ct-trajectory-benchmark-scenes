"""Composite defect primitives (cracks, pore clusters).

Defects are expanded into ordinary convex shapes with ``mu`` typically set to the
void value. They are appended after the structural shapes, so their default
priority is higher and the CSG resolution carves them out of the host material.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .geometry import euler_rotation_xyz, rotation_from_normal


COMPOSITE_KINDS = ("crack", "crack_field", "layer_stack", "pore_cluster")


def is_composite(spec: dict[str, Any]) -> bool:
    return spec.get("kind") in COMPOSITE_KINDS


def expand_spec(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one scene entry into a list of convex primitive specs."""
    kind = spec.get("kind")
    if kind == "crack":
        return _expand_crack(spec)
    if kind == "crack_field":
        return _expand_crack_field(spec)
    if kind == "layer_stack":
        return _expand_layer_stack(spec)
    if kind == "pore_cluster":
        return _expand_pore_cluster(spec)
    return [dict(spec)]


def _base_rotation(spec: dict[str, Any]) -> np.ndarray:
    if spec.get("normal") is not None:
        tangent = spec.get("tangent")
        return rotation_from_normal(
            np.asarray(spec["normal"], dtype=float),
            None if tangent is None else np.asarray(tangent, dtype=float),
        )
    return euler_rotation_xyz(spec.get("rotation_deg", [0, 0, 0]))


def _expand_crack(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """A planar or gently curved void.

    The crack lies in the local xy plane; ``normal`` (local z) is the direction it is
    invisible from and ``tangent`` (local x) is the direction ``extent[0]`` runs along.
    ``normal_drift_deg`` fans the sub-plates in the tangent/normal plane so the normal
    sweeps over the crack extent. That turns the signal-vs-angle spike of an ideal
    planar crack into a plateau, which is what a trajectory optimizer can actually
    descend into.

    Keep ``sin(normal_drift_deg / segments) < width * segments / extent[0]`` so that
    neighbouring sub-plates still contribute their full length inside the band.
    """
    name = spec["name"]
    center = np.asarray(spec.get("center", [0, 0, 0]), dtype=float)
    extent = np.asarray(spec.get("extent", [10.0, 10.0]), dtype=float)
    width = float(spec.get("width", 0.3))
    drift_deg = float(spec.get("normal_drift_deg", 0.0))
    segments = int(spec.get("segments", 1 if drift_deg == 0.0 else 7))
    if segments < 1:
        raise ValueError(f"Crack {name!r} needs at least one segment.")
    mu = float(spec.get("mu", 0.0))
    rotation = _base_rotation(spec)

    # 5 % overlap keeps the fan gap-free once the sub-plates are tilted.
    segment_length = extent[0] / segments
    primitives: list[dict[str, Any]] = []
    for index in range(segments):
        fraction = 0.5 if segments == 1 else index / (segments - 1)
        tilt_deg = -drift_deg / 2.0 + drift_deg * fraction
        tilt = euler_rotation_xyz([0.0, tilt_deg, 0.0])
        offset_local = np.array([(index + 0.5) / segments - 0.5, 0.0, 0.0]) * np.array(
            [extent[0], 0.0, 0.0]
        )
        primitives.append(
            {
                "name": f"{name}__s{index:02d}",
                "kind": "box",
                "center": (center + rotation @ offset_local).tolist(),
                "size": [segment_length * 1.05, float(extent[1]), width],
                "rotation_matrix": (rotation @ tilt).tolist(),
                "mu": mu,
                "material": spec.get("material"),
            }
        )
    return primitives


def _rotate_towards(normal: np.ndarray, tangent: np.ndarray, angle_deg: float, azimuth_deg: float) -> np.ndarray:
    """Tilt ``normal`` by ``angle_deg`` in a direction set by ``azimuth_deg``."""
    basis = rotation_from_normal(normal, tangent)
    angle = np.deg2rad(angle_deg)
    azimuth = np.deg2rad(azimuth_deg)
    local = np.array(
        [np.sin(angle) * np.cos(azimuth), np.sin(angle) * np.sin(azimuth), np.cos(angle)]
    )
    return basis @ local


def _expand_crack_field(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """A population of cracks sharing one normal family.

    A single sub-millimetre defect moves no volume-wide reconstruction metric. A
    *family* of them does, while each member stays small enough that a bulk-weighted
    view criterion never sees it individually. ``normal_jitter_deg`` spreads the plate
    normals around the family normal, so the population stays collectively anisotropic
    without every member sharing exactly one grazing great circle.
    """
    name = spec["name"]
    center = np.asarray(spec.get("center", [0, 0, 0]), dtype=float)
    region = np.asarray(spec.get("region", [10.0, 10.0, 10.0]), dtype=float)
    count = int(spec.get("count", 5))
    normal = np.asarray(spec.get("normal", [0, 0, 1]), dtype=float)
    tangent = spec.get("tangent")
    tangent = None if tangent is None else np.asarray(tangent, dtype=float)
    extent = np.asarray(spec.get("extent", [12.0, 8.0]), dtype=float)
    width = float(spec.get("width", 1.0))
    extent_jitter = float(spec.get("extent_jitter", 0.0))
    width_jitter = float(spec.get("width_jitter", 0.0))
    normal_jitter_deg = float(spec.get("normal_jitter_deg", 0.0))

    seed = spec.get("seed")
    if seed is None:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**32)
    rng = np.random.default_rng(int(seed))

    primitives: list[dict[str, Any]] = []
    for index in range(count):
        offset = rng.uniform(-0.5, 0.5, 3) * region
        tilt = normal_jitter_deg * float(rng.uniform(0.0, 1.0)) ** 0.5
        plate_normal = _rotate_towards(normal, tangent, tilt, float(rng.uniform(0.0, 360.0)))
        plate_extent = extent * (1.0 + extent_jitter * rng.uniform(-1.0, 1.0, 2))
        plate_width = width * (1.0 + width_jitter * float(rng.uniform(-1.0, 1.0)))
        primitives.extend(
            _expand_crack(
                {
                    **spec,
                    "kind": "crack",
                    "name": f"{name}__c{index:02d}",
                    "center": (center + offset).tolist(),
                    "normal": plate_normal.tolist(),
                    "tangent": None if tangent is None else tangent.tolist(),
                    "extent": plate_extent.tolist(),
                    "width": float(plate_width),
                }
            )
        )
    return primitives


def _expand_layer_stack(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """A regular stack of parallel planar voids, the LPBF lack-of-fusion signature.

    Unlike :func:`_expand_crack_field`, which scatters its members through a region,
    the members here sit on an exact lattice: ``count`` plates ``spacing`` apart along
    ``normal``. That regularity is the point. Viewed along the stack normal every plate
    projects onto a different detector row and the family is trivially resolved; viewed
    inside the stack plane all of them collapse onto a single detector line, so no
    amount of dose separates them. A trajectory that can only reach the second kind of
    direction therefore loses the family for geometric reasons, independent of the noise
    model.

    ``lateral_jitter`` displaces the plates inside their own plane (fraction of
    ``extent``) so the collapsed view is not a perfect rectangle; it does not change the
    normals, and hence not the anisotropy.

    ``stack_axis`` is the direction the centres march along, ``normal`` by default. Set it
    to something else to staircase the stack along an inclined wall while keeping every
    layer parallel: ``spacing`` is then measured along that axis, and the separation the
    stack can ever show is scaled by ``|stack_axis . normal|``.
    """
    name = spec["name"]
    center = np.asarray(spec.get("center", [0, 0, 0]), dtype=float)
    count = int(spec.get("count", 6))
    if count < 1:
        raise ValueError(f"Layer stack {name!r} needs at least one layer.")
    spacing = float(spec.get("spacing", 3.0))
    width = float(spec.get("width", 1.0))
    normal = np.asarray(spec.get("normal", [0, 0, 1]), dtype=float)
    normal = normal / float(np.linalg.norm(normal))
    stack_axis = spec.get("stack_axis")
    if stack_axis is None:
        axis = normal
    else:
        axis = np.asarray(stack_axis, dtype=float)
        axis = axis / float(np.linalg.norm(axis))
    projected = abs(float(np.dot(axis, normal)))
    if projected < 1e-6:
        raise ValueError(
            f"Layer stack {name!r}: stack_axis is parallel to the layers, so the members "
            "would coincide. Give it a component along the normal."
        )
    if spacing * projected <= width:
        raise ValueError(
            f"Layer stack {name!r}: the normal spacing {spacing * projected:.3f} must exceed "
            f"the layer width {width}, otherwise the plates merge into one slab."
        )
    tangent = spec.get("tangent")
    tangent = None if tangent is None else np.asarray(tangent, dtype=float)
    rotation = rotation_from_normal(normal, tangent)
    extent = np.asarray(spec.get("extent", [12.0, 8.0]), dtype=float)
    extent_jitter = float(spec.get("extent_jitter", 0.0))
    width_jitter = float(spec.get("width_jitter", 0.0))
    lateral_jitter = float(spec.get("lateral_jitter", 0.0))

    seed = spec.get("seed")
    if seed is None:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**32)
    rng = np.random.default_rng(int(seed))

    primitives: list[dict[str, Any]] = []
    for index in range(count):
        level = (index - 0.5 * (count - 1)) * spacing
        lateral = np.array([*(lateral_jitter * extent * rng.uniform(-0.5, 0.5, 2)), 0.0])
        plate_center = center + rotation @ lateral + axis * level
        plate_extent = extent * (1.0 + extent_jitter * rng.uniform(-1.0, 1.0, 2))
        plate_width = width * (1.0 + width_jitter * float(rng.uniform(-1.0, 1.0)))
        primitives.extend(
            _expand_crack(
                {
                    **spec,
                    "kind": "crack",
                    "name": f"{name}__l{index:02d}",
                    "center": plate_center.tolist(),
                    "normal": normal.tolist(),
                    "tangent": None if tangent is None else tangent.tolist(),
                    "extent": plate_extent.tolist(),
                    "width": float(plate_width),
                }
            )
        )
    return primitives


def _expand_pore_cluster(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """A deterministic cluster of spherical voids (Lunker)."""
    name = spec["name"]
    center = np.asarray(spec.get("center", [0, 0, 0]), dtype=float)
    cluster_radius = float(spec.get("cluster_radius", 5.0))
    count = int(spec.get("count", 5))
    radius_range = spec.get("pore_radius", [0.2, 0.6])
    r_min, r_max = float(radius_range[0]), float(radius_range[1])
    mu = float(spec.get("mu", 0.0))

    seed = spec.get("seed")
    if seed is None:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**32)
    rng = np.random.default_rng(int(seed))

    primitives: list[dict[str, Any]] = []
    while len(primitives) < count:
        candidate = rng.uniform(-1.0, 1.0, 3)
        if float(np.dot(candidate, candidate)) > 1.0:
            continue
        index = len(primitives)
        primitives.append(
            {
                "name": f"{name}__p{index:02d}",
                "kind": "sphere",
                "center": (center + candidate * cluster_radius).tolist(),
                "radius": float(rng.uniform(r_min, r_max)),
                "mu": mu,
                "material": spec.get("material"),
            }
        )
    return primitives
