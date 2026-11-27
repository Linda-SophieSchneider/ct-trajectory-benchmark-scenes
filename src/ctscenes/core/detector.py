"""Detector coverage: does every candidate view see the whole object?

A trajectory comparison is only fair if all arms measure the same object. That is not
automatic: an elevated source projects a tall part further up the detector than an
equatorial one does, so a part that fits a circular scan can fall off the detector for a
band or a sphere. The earlier lof_plate_v2 object did exactly that -- 6 of 20 views for a
+-15 deg band and 14 of 20 for a free sphere were truncated while the circle saw the part
whole -- which penalised precisely the arms under test.

Check this before running any reconstruction experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .scene import MaterialShape, Scene
from .trajectories import View


@dataclass(frozen=True)
class DetectorSpec:
    """A flat detector facing the source, sized in millimetres."""

    source_distance: float = 500.0
    detector_distance: float = 900.0
    pixels: int = 256
    pixel_size: float = 0.5

    @property
    def half_size(self) -> float:
        return 0.5 * self.pixels * self.pixel_size

    @property
    def fov_radius(self) -> float:
        """Reconstructable radius at the isocentre."""
        return self.half_size * self.source_distance / self.detector_distance


def surface_points(shape: MaterialShape, rim_samples: int = 48) -> np.ndarray:
    """Points on a shape's surface that bound its projection.

    Not the axis-aligned bounding box: a cylinder's box corner sits up to 41 % further
    from the axis than the cylinder does, which turns a comfortable fit into a false
    truncation warning.
    """
    rotation = shape.rotation if shape.rotation is not None else np.eye(3)
    center = np.asarray(shape.center, dtype=float)
    if shape.kind == "box":
        half = np.asarray(shape.size, dtype=float) / 2.0
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        return center + (signs * half) @ rotation.T
    if shape.kind == "cylinder":
        angles = np.linspace(0.0, 2.0 * np.pi, rim_samples, endpoint=False)
        rim = np.stack([shape.radius * np.cos(angles), shape.radius * np.sin(angles)], axis=1)
        local = np.concatenate(
            [np.column_stack([rim, np.full(rim_samples, +shape.height / 2.0)]),
             np.column_stack([rim, np.full(rim_samples, -shape.height / 2.0)])]
        )
        return center + local @ rotation.T
    if shape.kind == "mesh":
        vertices = shape.mesh_field().vertices
        step = max(1, len(vertices) // 4000)
        return center + vertices[::step] @ rotation.T
    axes = np.concatenate([np.eye(3), -np.eye(3)]) * shape.radius
    return center + axes


def scene_surface_points(scene: Scene, include_features: bool = False) -> np.ndarray:
    shapes = list(scene.shapes)
    if not include_features:
        feature_members = {s.name for f in scene.features for s in scene.feature_shapes(f)}
        shapes = [s for s in shapes if s.name not in feature_members]
    return np.concatenate([surface_points(shape) for shape in shapes])


def projection_extent(
    points: np.ndarray, source: np.ndarray, detector: DetectorSpec
) -> tuple[float, float]:
    """Half-extents of the projected point cloud on the detector, in mm (across, along z)."""
    source = np.asarray(source, dtype=float)
    axis = -source / np.linalg.norm(source)
    up = np.array([0.0, 0.0, 1.0])
    up = up - axis * float(up @ axis)
    norm = float(np.linalg.norm(up))
    up = up / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up, axis)
    rays = points - source
    depth = rays @ axis
    if np.any(depth <= 1e-6):
        return float("inf"), float("inf")
    scale = detector.detector_distance / depth
    return float(np.abs((rays @ right) * scale).max()), float(np.abs((rays @ up) * scale).max())


def truncated_views(
    scene: Scene, views: Sequence[View], detector: DetectorSpec | None = None
) -> list[int]:
    """Indices of the views whose projection leaves the detector."""
    detector = detector or DetectorSpec()
    points = scene_surface_points(scene)
    limit = detector.half_size
    return [
        index
        for index, view in enumerate(views)
        if max(projection_extent(points, np.asarray(view.source, dtype=float), detector)) > limit
    ]


def coverage_report(
    scene: Scene, view_sets: dict[str, Sequence[View]], detector: DetectorSpec | None = None
) -> dict[str, dict[str, float]]:
    """Per trajectory: worst projected extent and how many views truncate."""
    detector = detector or DetectorSpec()
    points = scene_surface_points(scene)
    report: dict[str, dict[str, float]] = {}
    for name, views in view_sets.items():
        extents = [
            projection_extent(points, np.asarray(view.source, dtype=float), detector)
            for view in views
        ]
        report[name] = {
            "max_across_mm": max(e[0] for e in extents),
            "max_along_axis_mm": max(e[1] for e in extents),
            "detector_half_size_mm": detector.half_size,
            "truncated_views": float(sum(1 for e in extents if max(e) > detector.half_size)),
            "views": float(len(views)),
        }
    return report
