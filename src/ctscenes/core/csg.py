"""Ordered CSG resolution along a ray.

Shapes are resolved with painter semantics: where several shapes overlap, the one
with the highest ``priority`` determines the local attenuation. This is what makes
voids (cracks, pores) expressible -- a shape with ``mu = 0`` and a high priority
carves material out of the host body instead of adding to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol

import numpy as np


class Traceable(Protocol):
    name: str
    mu: float
    priority: float

    def ray_interval(self, origin: np.ndarray, direction: np.ndarray) -> tuple[float, float] | None:
        ...


@dataclass(frozen=True)
class RayPath:
    """Result of tracing one ray through an ordered shape list."""

    mu_length: float
    """Line integral of mu along the ray, overlaps resolved (no double counting)."""

    total_length: float
    """Length of ray inside any shape."""

    length_by_shape: dict[str, float] = field(default_factory=dict)
    """Effective (visible) length per shape, after higher-priority shapes carved it."""

    contrast_by_shape: dict[str, float] = field(default_factory=dict)
    """|mu_shape - mu_displaced| * length, i.e. the line-integral perturbation the
    shape causes relative to the material it replaces. This is the defect signal."""

    @property
    def transmission(self) -> float:
        return float(np.exp(-self.mu_length))


def trace_ray(shapes: Iterable[Traceable], origin: np.ndarray, direction: np.ndarray) -> RayPath:
    shape_list = list(shapes)
    origin_t = (float(origin[0]), float(origin[1]), float(origin[2]))
    direction_t = (float(direction[0]), float(direction[1]), float(direction[2]))
    spans: list[tuple[float, float, int]] = []
    for index, shape in enumerate(shape_list):
        if getattr(shape, "kind", None) == "mesh":
            # a non-convex mesh can be entered several times along one ray
            intervals = shape.ray_intervals(origin_t, direction_t)
        else:
            interval = shape.ray_interval(origin_t, direction_t)
            intervals = () if interval is None else (interval,)
        for interval in intervals:
            t_enter = max(float(interval[0]), 0.0)
            t_exit = float(interval[1])
            if t_exit <= t_enter:
                continue
            spans.append((t_enter, t_exit, index))

    if not spans:
        return RayPath(mu_length=0.0, total_length=0.0)

    breakpoints = sorted({value for span in spans for value in span[:2]})
    mu_length = 0.0
    total_length = 0.0
    length_by_shape: dict[str, float] = {}
    contrast_by_shape: dict[str, float] = {}

    for t_start, t_end in zip(breakpoints, breakpoints[1:]):
        segment = t_end - t_start
        if segment <= 0.0:
            continue
        midpoint = 0.5 * (t_start + t_end)
        covering = [index for t_enter, t_exit, index in spans if t_enter <= midpoint <= t_exit]
        if not covering:
            continue
        covering.sort(key=lambda index: (shape_list[index].priority, index))
        winner = shape_list[covering[-1]]
        displaced_mu = shape_list[covering[-2]].mu if len(covering) > 1 else 0.0

        mu_length += winner.mu * segment
        total_length += segment
        length_by_shape[winner.name] = length_by_shape.get(winner.name, 0.0) + segment
        contrast = abs(winner.mu - displaced_mu) * segment
        contrast_by_shape[winner.name] = contrast_by_shape.get(winner.name, 0.0) + contrast

    return RayPath(
        mu_length=mu_length,
        total_length=total_length,
        length_by_shape=length_by_shape,
        contrast_by_shape=contrast_by_shape,
    )


def resolved_mu_at(shapes: Iterable[Traceable], points: np.ndarray, containment) -> np.ndarray:
    """Resolve mu on a point set using the same painter semantics as ``trace_ray``.

    ``containment(shape, points)`` must return a boolean mask.
    """
    ordered = sorted(enumerate(shapes), key=lambda item: (item[1].priority, item[0]))
    values = np.zeros(points.shape[:-1] if points.ndim > 1 else (len(points),), dtype=np.float32)
    for _, shape in ordered:
        mask = containment(shape, points)
        values[mask] = np.float32(shape.mu)
    return values
