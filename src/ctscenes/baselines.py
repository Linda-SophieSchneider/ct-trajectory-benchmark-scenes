"""Baseline trajectories and the knowledge each one gets.

Known to every baseline: host mesh and pose, build direction, fixture (block) geometry and material, acquisition
geometry and the reachable elevation band. Never known: defects (positions, sizes, normals) and dense
inclusions. :func:`prior_scene` builds the scene a baseline may see. Only ``defect_aware_greedy`` receives the
true scene; it is a reference, not an upper bound, and should not be ranked with the others.

* ``circle``: circular orbit in the turntable plane.
* ``tilted``: great circle in the plane normal to the build direction, tilted by at most e_max.
* ``orbit_search``: best member of a parametric orbit family under the prior objective.
* ``saddle``: sinusoidal orbit with two cycles per turn and amplitude e_max.
* ``prior_greedy``: greedy view selection under the defect prior: layer units with the build direction as
  normal, contour units near the surface with the local surface normal.
* ``tuy_greedy``: greedy view selection for data completeness only (soft Tuy condition).
* ``defect_aware_greedy``: greedy view selection with the true defects (reference only).
"""

from __future__ import annotations

import copy

import numpy as np

from .core.meshhost import field
from .core.mesh_instances import rotation_about
from .core.optimizers import circle, family_search, greedy
from .core.planning import (DEFECT_SHARE, DEFECT_TAU, GRAZING, PlanningModel, Units, band_pool, build_units,
                            geometric_quality, point_transmission)
from .core.scene import Scene

POOL_SIZE = 1500
RADIUS = 500.0
PRIOR_POINTS = 24          # per prior type
LAYER_ASPECT = 7.5 / 0.9   # typical extent / thickness of a layer plate
CONTOUR_ASPECT = 5.5 / 0.9
METHODS = ("circle", "tilted", "orbit_search", "saddle", "prior_greedy", "tuy_greedy", "defect_aware_greedy")
RANKED = METHODS[:-1]      # baselines that see only the prior scene


def prior_scene(problem: dict) -> dict:
    """What a real system knows: host and fixture block, no defects, no inclusions."""
    sc = copy.deepcopy(problem["scene"])
    sc["features"] = []
    sc["shapes"] = [s for s in sc["shapes"] if s["name"] == "host" or s["name"].startswith("blocker_")]
    return sc


def build_direction(problem: dict) -> np.ndarray:
    if "build_direction" in problem:
        return np.asarray(problem["build_direction"], float)
    return np.asarray(problem["scene"]["shapes"][0]["rotation_matrix"], float)[:, 2]


def prior_units(problem: dict, rng_seed: int) -> Units:
    """Completeness units of the prior scene plus layer and contour prior units in the defect half."""
    sc = Scene.from_dict(prior_scene(problem))
    tuy = build_units(sc)                       # completeness only, weights sum to 1
    h = problem["scene"]["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    R, c = np.asarray(h["rotation_matrix"], float), np.asarray(h["center"], float)
    rng = np.random.default_rng([rng_seed, 21])
    deep = f.sample_interior(4 * PRIOR_POINTS, rng, min_depth=1.0)[:PRIOR_POINTS]
    near = f.sample_interior(64 * PRIOR_POINTS, rng, min_depth=0.6)
    near = near[-f.sdf_at(near) <= 3.0][:PRIOR_POINTS]
    b = build_direction(problem)
    pts = np.vstack([deep @ R.T + c, near @ R.T + c])
    normals = np.vstack([np.repeat(b[None, :], len(deep), 0), f.normal(near) @ R.T])
    aspect = np.r_[np.full(len(deep), LAYER_ASPECT), np.full(len(near), CONTOUR_ASPECT)]
    w = np.r_[np.full(len(deep), 0.5 / len(deep)), np.full(len(near), 0.5 / len(near))] * DEFECT_SHARE
    return Units(points=np.vstack([pts, tuy.points]),
                 point_index=np.r_[np.arange(len(pts)), tuy.point_index + len(pts)],
                 normals=np.vstack([normals, tuy.normals]),
                 kind=np.r_[np.full(len(pts), GRAZING), tuy.kind],
                 aspect=np.r_[aspect, tuy.aspect], tau=np.r_[np.full(len(pts), DEFECT_TAU), tuy.tau],
                 weights=np.r_[w, tuy.weights * (1.0 - DEFECT_SHARE)], n_defect=len(pts))


class UnitsModel(PlanningModel):
    """PlanningModel with given units, traced in a given scene."""

    def __init__(self, scene: Scene, units: Units, elevation_max_deg: float):
        self.scene, self.objective, self.radius = scene, "saturated", RADIUS
        self.elevation_max_deg = float(elevation_max_deg)
        self.units, self.members = units, []
        self.weights, self.tau = units.weights, units.tau
        self.pool = band_pool(POOL_SIZE, RADIUS, elevation_max_deg)
        self._pool_dirs = self.pool / np.linalg.norm(self.pool, axis=1, keepdims=True)
        self.sqrt_point_transmission = np.sqrt(point_transmission(scene, units.points, self.pool))
        self.Q = geometric_quality(units, self.pool) * self.sqrt_point_transmission[units.point_index]
        self.evaluations = 0


def tilted_circle(problem: dict, k: int, emax: float) -> np.ndarray:
    """Great circle in the plane normal to the build direction, tilted by at most e_max."""
    n = build_direction(problem)
    n = n if n[2] >= 0 else -n
    t = float(np.degrees(np.arccos(min(1.0, n[2]))))
    nh = np.array([n[0], n[1], 0.0])
    axis = np.cross([0.0, 0.0, 1.0], nh) if np.linalg.norm(nh) > 1e-9 else np.array([1.0, 0.0, 0.0])
    axis /= np.linalg.norm(axis)
    m = rotation_about(axis, min(t, emax)) @ np.array([0.0, 0.0, 1.0])
    v = np.cross(m, axis)
    th = 2 * np.pi * np.arange(k) / k
    return RADIUS * (np.cos(th)[:, None] * axis + np.sin(th)[:, None] * v)


def saddle(k: int, emax: float) -> np.ndarray:
    """Sinusoidal orbit with two cycles per turn and amplitude e_max."""
    phi = 2 * np.pi * np.arange(k) / k
    e = np.deg2rad(emax) * np.sin(2 * phi)
    return RADIUS * np.column_stack([np.cos(e) * np.cos(phi), np.cos(e) * np.sin(phi), np.sin(e)])


def plan_all(problem: dict, k: int, emax: float, models: dict | None = None) -> tuple[dict, dict]:
    """Source positions (k, 3) of every baseline for ``k`` views; ``models`` (returned) can be passed back to
    reuse the planning models of the same scene for another budget."""
    if models is None:
        known = Scene.from_dict(prior_scene(problem))
        models = {"prior": UnitsModel(known, prior_units(problem, problem["seed"]), emax),
                  "tuy": PlanningModel(known, pool_size=POOL_SIZE, radius=RADIUS, elevation_max_deg=emax),
                  "defect_aware": PlanningModel(Scene.from_dict(problem["scene"]), pool_size=POOL_SIZE, radius=RADIUS,
                                          elevation_max_deg=emax)}
    views = {"circle": circle(models["tuy"], k).sources, "tilted": tilted_circle(problem, k, emax),
             "orbit_search": family_search(models["prior"], k).sources, "saddle": saddle(k, emax),
             "prior_greedy": greedy(models["prior"], k).sources, "tuy_greedy": greedy(models["tuy"], k).sources,
             "defect_aware_greedy": greedy(models["defect_aware"], k).sources}
    return {m: np.asarray(v, float) for m, v in views.items()}, models
