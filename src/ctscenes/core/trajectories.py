from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import fibonacci_sphere, unit


@dataclass(frozen=True)
class View:
    name: str
    source: np.ndarray
    look_at: np.ndarray

    @property
    def direction_to_center(self) -> np.ndarray:
        return unit(self.look_at - self.source)


def make_views(config: dict[str, Any], source_radius: float) -> list[View]:
    kind = config.get("kind", "circle")
    n = int(config.get("n_views", 60))
    look_at = np.asarray(config.get("look_at", [0, 0, 0]), dtype=float)
    if kind == "circle":
        return _circle_views(n, source_radius, look_at, float(config.get("z", 0.0)))
    if kind == "helix":
        return _helix_views(
            n,
            source_radius,
            look_at,
            float(config.get("z_min", -50.0)),
            float(config.get("z_max", 50.0)),
            float(config.get("turns", 1.0)),
        )
    if kind == "explicit":
        sources = np.asarray(config["sources"], dtype=float)
        if sources.ndim != 2 or sources.shape[1] != 3:
            raise ValueError("explicit trajectory needs 'sources' as an (n, 3) list.")
        names = config.get("names")
        return [
            View(names[i] if names else f"view_{i:03d}", source, look_at)
            for i, source in enumerate(sources)
        ]
    if kind == "band":
        return _band_views(n, source_radius, look_at, float(config.get("elevation_deg", 30.0)))
    if kind == "saddle":
        return _saddle_views(
            n,
            source_radius,
            look_at,
            float(config.get("amplitude", 40.0)),
            float(config.get("lobes", 2.0)),
            float(config.get("phase_deg", 0.0)),
        )
    if kind == "sphere":
        return [
            View(f"sphere_{i:03d}", point + look_at, look_at)
            for i, point in enumerate(fibonacci_sphere(n, source_radius))
        ]
    raise ValueError(f"Unsupported trajectory kind: {kind}")


def _band_views(n: int, radius: float, look_at: np.ndarray, elevation_deg: float) -> list[View]:
    """Equal-area sampling of a spherical band |elevation| <= elevation_deg.

    This is the reachable source set of a two-axis manipulator, and the shape most
    real benches actually offer: a full azimuth sweep with limited elevation.
    """
    limit = float(np.sin(np.deg2rad(elevation_deg)))
    golden = np.pi * (3.0 - np.sqrt(5.0))
    views = []
    for i in range(n):
        fraction = 0.5 if n == 1 else i / (n - 1)
        sin_phi = -limit + 2.0 * limit * fraction
        cos_phi = np.sqrt(max(0.0, 1.0 - sin_phi * sin_phi))
        theta = golden * i
        source = look_at + radius * np.array(
            [-cos_phi * np.sin(theta), cos_phi * np.cos(theta), sin_phi], dtype=float
        )
        views.append(View(f"band_{i:03d}", source, look_at))
    return views


def _saddle_views(
    n: int, radius: float, look_at: np.ndarray, amplitude: float, lobes: float, phase_deg: float
) -> list[View]:
    """Circle modulated in z -- the cheapest way to break a trajectory out of one plane."""
    views = []
    phase = np.deg2rad(phase_deg)
    for i, angle in enumerate(np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)):
        z = amplitude * np.sin(lobes * angle + phase)
        source = look_at + np.array([np.cos(angle) * radius, np.sin(angle) * radius, z], dtype=float)
        views.append(View(f"saddle_{i:03d}", source, look_at))
    return views


def _circle_views(n: int, radius: float, look_at: np.ndarray, z: float) -> list[View]:
    views = []
    for i, angle in enumerate(np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)):
        source = look_at + np.array([np.cos(angle) * radius, np.sin(angle) * radius, z], dtype=float)
        views.append(View(f"circle_{i:03d}", source, look_at))
    return views


def _helix_views(n: int, radius: float, look_at: np.ndarray, z_min: float, z_max: float, turns: float) -> list[View]:
    views = []
    angles = np.linspace(0.0, 2.0 * np.pi * turns, n, endpoint=False)
    zs = np.linspace(z_min, z_max, n)
    for i, (angle, z) in enumerate(zip(angles, zs)):
        source = look_at + np.array([np.cos(angle) * radius, np.sin(angle) * radius, z], dtype=float)
        views.append(View(f"helix_{i:03d}", source, look_at))
    return views
