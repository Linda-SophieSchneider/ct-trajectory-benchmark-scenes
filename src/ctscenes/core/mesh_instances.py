"""Seeded random instances on real part geometries (Thingi10K meshes) with build-direction defects.

An instance is a 3D-printing model from Thingi10K used as the host body, mounted on the turntable in
a random pose, scaled into the untruncated envelope (r <= 18 mm, |z| <= 28 mm) and filled with defects
whose orientation follows from how the part was built:

* **layer lack-of-fusion stacks**: planar voids in the build layers. Their normal is the build
  direction, the mesh's own +z axis (the print orientation of a Thingiverse model), up to 2 deg jitter;
* **near-surface contour defects**: planar voids up to 3 mm below the surface and parallel to it, from
  the contour scan. Their normal follows the local surface normal, so on walls it differs from the
  build direction, which creates directional conflict without imposing it;
* **a pore cluster** (gas or keyhole porosity) deep inside the material, in half of the instances;

Feature names follow the scoring convention: every planar defect starts with ``lof`` (layer
stacks ``lof_<i>``, contour defects ``lof_contour_<i>``) and the pore cluster is ``pores``.
* **dense inclusions** (e.g. tungsten or unmelted powder of a heavier alloy) as clutter.

The mount pose sets the angle between the build direction and the scan axis: upright, tilted or
lying. All draws come from ``default_rng([seed, 7])``; the defect members are checked to lie at least
a margin inside the material and apart from each other.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .defects import expand_spec
from .meshhost import DATA, field, load_mesh

MANIFEST = DATA / "thingi10k_manifest.json"
R_ENV, Z_ENV = 18.0, 28.0          # mm, envelope that never truncates at SID 500 mm
MIN_DEPTH = 1.5                    # mm, a part must be at least 3 mm thick somewhere
LAYER_MARGIN, CONTOUR_MARGIN, GAP = 0.8, 0.4, 1.0
PLATE_WIDTH = (0.6, 1.2)           # mm, plate thickness of every planar defect
MOUNTS = {"upright": (0.0, 3.0), "tilted": (5.0, 60.0), "lying": (75.0, 90.0)}
MOUNT_P = (0.4, 0.4, 0.2)


@lru_cache(maxsize=4)
def manifest(path: str | None = None) -> list[dict[str, Any]]:
    """Host manifest: the 474 technical Thingi10K models with license, author and source of each."""
    return json.loads((Path(path) if path else MANIFEST).read_text())


def rotation_about(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.deg2rad(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _perp(n: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    v -= (v @ n) * n
    return v / np.linalg.norm(v)


def _jitter(n: np.ndarray, max_deg: float, rng: np.random.Generator) -> np.ndarray:
    return rotation_about(_perp(n, rng), max_deg * np.sqrt(rng.uniform())) @ n


def _box_samples(prim: dict, n: int = 5) -> np.ndarray:
    """Corners and a mid-plane grid of one plate, world frame."""
    R = np.asarray(prim["rotation_matrix"], float)
    h = np.asarray(prim["size"], float) / 2.0
    g = np.linspace(-1, 1, n)
    mid = np.array([[a, b, 0.0] for a in g for b in g])
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return np.asarray(prim["center"], float) + (np.vstack([mid, corners]) * h) @ R.T


def _min_dist(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return np.inf
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min())


class _Placer:
    """Checks candidate defects against the host's distance field and the defects already placed."""

    def __init__(self, f, R: np.ndarray, center: np.ndarray):
        self.f, self.R, self.c = f, R, center
        self.taken: list[np.ndarray] = []

    def to_local(self, pts: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(pts) - self.c) @ self.R

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        return np.atleast_2d(pts) @ self.R.T + self.c

    def depth(self, world_pts: np.ndarray) -> np.ndarray:
        return -self.f.sdf_at(self.to_local(world_pts))

    def accept(self, spec: dict, margin: float) -> bool:
        try:
            prims = expand_spec(spec)
        except ValueError:
            return False
        pts = np.vstack([_box_samples(p) if p["kind"] == "box" else
                         np.asarray(p["center"], float)[None, :] for p in prims])
        if np.any(self.depth(pts) < margin):
            return False
        if any(_min_dist(pts, t) < GAP for t in self.taken):
            return False
        self.taken.append(pts)
        return True

    def accept_points(self, pts: np.ndarray, radius: float) -> bool:
        if np.any(self.depth(pts) < radius + 0.4):
            return False
        if any(_min_dist(pts, t) < GAP + radius for t in self.taken):
            return False
        self.taken.append(pts)
        return True


def sample_mesh_problem(seed: int, manifest_path: str | None = None) -> dict[str, Any] | None:
    """One instance, or ``None`` when the drawn part is too thin or no defect fits."""
    rng = np.random.default_rng([seed, 7])
    entries = manifest(manifest_path)
    entry = entries[int(rng.integers(len(entries)))]
    mesh_file = entry["mesh_file"]

    # ---- mount pose: build direction (local +z) tilted by beta from the scan axis
    mode = str(rng.choice(list(MOUNTS), p=MOUNT_P))
    beta = float(rng.uniform(*MOUNTS[mode]))
    spin, alpha = float(rng.uniform(0, 360)), float(rng.uniform(0, 360))
    axis_h = np.array([np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha)), 0.0])
    R = rotation_about(axis_h, beta) @ rotation_about([0, 0, 1], spin)

    # ---- scale into the envelope (computed on the raw mesh, then the field is built at that scale)
    V, _ = load_mesh(mesh_file)
    V = V - 0.5 * (V.min(0) + V.max(0))
    W = V @ R.T
    W = W - 0.5 * (W.min(0) + W.max(0))
    s_max = min(R_ENV / np.hypot(W[:, 0], W[:, 1]).max(), Z_ENV / np.abs(W[:, 2]).max())
    scale = float(round(s_max * rng.uniform(0.65, 1.0), 6))
    f = field(mesh_file, scale)
    if f.max_depth < MIN_DEPTH:
        return None
    lo, hi = f.bbox()
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ R.T
    center = -0.5 * (corners.min(0) + corners.max(0))
    place = _Placer(f, R, center)
    host_mu = float(rng.uniform(0.03, 0.10))
    build_dir = R @ np.array([0.0, 0.0, 1.0])

    shapes: list[dict[str, Any]] = [{"name": "host", "kind": "mesh", "mesh_file": mesh_file, "mesh_scale": scale,
                                     "center": center.tolist(), "rotation_matrix": R.tolist(), "mu": host_mu}]
    features: list[dict[str, Any]] = []

    def interior(min_depth: float, n: int = 64) -> np.ndarray:
        return place.to_world(f.sample_interior(n, rng, min_depth=min_depth))

    # ---- layer lack-of-fusion stacks
    n_layer = int(rng.choice([0, 1, 2, 3], p=[0.1, 0.45, 0.3, 0.15]))
    n_contour = int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
    if n_layer == 0 and n_contour == 0:
        n_layer = 1
    for i in range(n_layer):
        width = float(rng.uniform(*PLATE_WIDTH))
        count = int(rng.integers(1, 6))
        spacing = float(rng.uniform(max(1.5, width + 0.4), 3.0))
        extent = float(rng.uniform(3.0, 12.0))
        normal = _jitter(build_dir, 2.0, rng)
        for attempt in range(60):
            if attempt and attempt % 15 == 0:
                extent = max(2.5, 0.8 * extent)
                count = max(1, count - 1)
            cand = interior(LAYER_MARGIN + width, 8)
            if len(cand) == 0:
                break
            spec = {"name": f"lof_{i}", "kind": "layer_stack", "center": cand[0].tolist(), "normal": normal.tolist(),
                    "tangent": _perp(normal, rng).tolist(), "count": count, "spacing": spacing, "width": width,
                    "extent": [extent, 0.8 * extent], "lateral_jitter": 0.3, "mu": 0.0,
                    "seed": int(seed * 10 + i), "origin": "layer"}
            if place.accept(spec, LAYER_MARGIN):
                features.append(spec)
                break

    # ---- near-surface contour defects, parallel to the local surface
    for i in range(n_contour):
        width = float(rng.uniform(*PLATE_WIDTH))
        extent = float(rng.uniform(3.0, 8.0))
        for attempt in range(80):
            if attempt and attempt % 20 == 0:
                extent = max(2.0, 0.8 * extent)
            local = f.sample_interior(256, rng, min_depth=CONTOUR_MARGIN + width)
            d = -f.sdf_at(local)
            local = local[(d >= CONTOUR_MARGIN + 0.5 * width) & (d <= 3.0)]
            if len(local) == 0:
                continue
            p = local[0]
            n_world = R @ f.normal(p[None, :])[0]
            spec = {"name": f"lof_contour_{i}", "kind": "layer_stack", "center": place.to_world(p)[0].tolist(),
                    "normal": n_world.tolist(), "tangent": _perp(n_world, rng).tolist(), "count": 1, "spacing": 1.0,
                    "width": width, "extent": [extent, 0.8 * extent], "mu": 0.0, "seed": int(seed * 10 + 5 + i),
                    "origin": "contour"}
            if place.accept(spec, CONTOUR_MARGIN):
                features.append(spec)
                break

    if not any(ft["kind"] == "layer_stack" for ft in features):
        return None

    # ---- pores and dense inclusions
    n_pores = int(rng.choice([0, 1], p=[0.5, 0.5]))   # one cluster at most, named "pores" as the scoring expects
    for i in range(n_pores):
        for _ in range(30):
            cand = interior(2.5, 4)
            if len(cand) == 0:
                break
            depth = float(place.depth(cand[:1])[0])
            radius = min(3.0, depth - 1.0)
            if radius < 1.0:
                continue
            spec = {"name": "pores", "kind": "pore_cluster", "center": cand[0].tolist(), "cluster_radius": radius,
                    "count": int(rng.integers(4, 11)), "pore_radius": [0.2, 0.5], "mu": 0.0,
                    "seed": int(seed * 10 + 8 + i)}
            prims = expand_spec(spec)
            pts = np.array([p["center"] for p in prims])
            if place.accept_points(pts, 0.5):
                features.append(spec)
                break
    n_incl = int(rng.choice([0, 1, 2, 3], p=[0.6, 0.2, 0.1, 0.1]))
    for i in range(n_incl):
        r = float(rng.uniform(0.4, 1.2))
        for _ in range(30):
            cand = interior(r + 0.5, 4)
            if len(cand) and place.accept_points(cand[:1], r):
                shapes.append({"name": f"clutter_{i}", "kind": "sphere", "center": cand[0].tolist(), "radius": r,
                               "mu": float(rng.uniform(0.2, 0.4))})
                break

    stacks = [ft for ft in features if ft["kind"] == "layer_stack"]
    tilts = [float(np.degrees(np.arccos(min(1.0, abs(np.asarray(ft["normal"])[2]))))) for ft in stacks]
    rng_acq = np.random.default_rng([seed, 1])
    k = int(rng_acq.choice([10, 20, 40]))
    e_max = float(rng_acq.choice([15.0, 40.0]))
    return {
        "scene": {"name": f"mesh_{seed}", "source_radius": 500.0, "shapes": shapes, "features": features, "rois": []},
        "k": k, "elevation_max_deg": e_max, "seed": seed,
        "descriptors": {
            "seed": seed, "file_id": entry["file_id"], "license": entry["license"], "mount": mode,
            "build_tilt_deg": beta, "scale": scale, "host_mu": host_mu, "volume_mm3": f.volume_mm3,
            "max_depth_mm": f.max_depth, "n_layer": sum(ft.get("origin") == "layer" for ft in stacks),
            "n_contour": sum(ft.get("origin") == "contour" for ft in stacks),
            "n_pores": sum(ft["kind"] == "pore_cluster" for ft in features), "n_clutter": len(shapes) - 1,
            "n_families": len(stacks), "min_family_tilt_deg": min(tilts), "max_family_tilt_deg": max(tilts),
            "k": k, "elevation_max_deg": e_max,
        },
    }


def with_cell(problem: dict[str, Any], k: int, e_max: float) -> dict[str, Any]:
    """Copy of a mesh problem with the acquisition cell (view budget k, elevation range e_max) set directly.

    Geometry, defects and mount come from default_rng([seed, 7]) and do not depend on k or e_max, which are
    drawn afterwards from default_rng([seed, 1]); a recipe can therefore override them.
    """
    import copy

    out = copy.deepcopy(problem)
    out["k"], out["elevation_max_deg"] = int(k), float(e_max)
    out["descriptors"]["k"], out["descriptors"]["elevation_max_deg"] = int(k), float(e_max)
    out["cell_override"] = [int(k), float(e_max)]
    return out
