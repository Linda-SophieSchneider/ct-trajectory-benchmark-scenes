"""Scene families with one difficulty dial each.

Every family starts from the same seeded base scene, a technical Thingi10K part with build-direction defects
(see :mod:`ctscenes.core.mesh_instances`), and changes one factor in four levels; everything else stays fixed.

* ``F1`` occlusion: a steel block beside the part. The level is the spectral transmission of the block along
  the ray through the part centre (1, 0.3, 0.05, 0.005), set by its radial thickness at fixed material.
  ``mu`` of the block is the effective value -ln(T)/t, used by monochromatic data and by the planners, so the
  level holds in both models; ``mu_ref`` (Fe at E_ref) is used by the polychromatic class projections.
* ``F2`` oversize: the part is turned so that its longest horizontal axis lies along x and stretched along x to
  0.8, 1.2, 2 or 3 times the field of view. Defects move with the stretch but keep shape and normals. The
  stretched mesh is written to the mesh cache.
* ``F3`` re-mount tilt: the same upright part, rigidly re-mounted with its build direction tilted by 0, 10, 20
  or 35 degrees. Defects keep their place in the part frame.
* ``F4`` contour angle: layer stacks plus one contour defect stack on a surface whose normal makes 0, 30, 60
  or 90 degrees with the build direction. At 0 degrees the contour defects are parallel to the layers.

Base scenes need at least two layer plates. Hosts with ``thing_id % 5 == 0`` form a held-out split
(``held_out``); ``split="train"`` excludes them, ``split="held_out"`` uses only them, ``split="all"`` both.
Draws for the family factors use their own streams ``default_rng([seed, 11..13])``, so the base scene does not
depend on the family.
"""

from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np

from .core.defects import expand_spec
from .core.mesh_instances import _Placer, _perp, manifest, rotation_about, sample_mesh_problem
from .core.meshhost import cache_dir, field, load_mesh

FAMILIES = ("F1", "F2", "F3", "F4")
NAMES = {"F1": "occlusion", "F2": "oversize", "F3": "remount_tilt", "F4": "contour_angle"}
UNITS = {"F1": "spectral transmission", "F2": "length / field of view", "F3": "degrees", "F4": "degrees"}
SPLITS = ("train", "held_out", "all")
LEVELS = {"F2": (0.8, 1.2, 2.0, 3.0), "F1": (1.0, 0.3, 0.05, 0.005), "F3": (0.0, 10.0, 20.0, 35.0), "F4": (0.0, 30.0, 60.0, 90.0)}
GRID_HALF = 28.0          # mm, every part and block must lie inside the reconstruction grid (+-28.9 mm)
BLOCK_GAP = 1.0           # mm between host and block
BLOCK_SPAN_DEG = 60.0     # azimuth covered by the block, seen from the part centre
CONFLICT_TOL_DEG = 7.5    # surface normal within this of the level angle (F4)
E_MAX = 35.0              # deg, default reachable elevation band of the source


def held_out(thing_id: int) -> bool:
    return int(thing_id) % 5 == 0


@lru_cache(maxsize=1)
def _things() -> dict:
    return {e["file_id"]: e["thing_id"] for e in manifest()}


def plate_count(problem: dict) -> int:
    return int(sum(f["count"] for f in problem["scene"]["features"] if f["kind"] == "layer_stack"))


def host_vertices(problem: dict) -> np.ndarray:
    h = problem["scene"]["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    return f.vertices @ np.asarray(h["rotation_matrix"]).T + np.asarray(h["center"])


def build_direction(problem: dict) -> np.ndarray:
    if "build_direction" in problem:
        return np.asarray(problem["build_direction"], float)
    return np.asarray(problem["scene"]["shapes"][0]["rotation_matrix"], float)[:, 2]


def base_problem(seed: int, upright: bool = False, split: str = "train") -> dict | None:
    """Mesh instance usable as a base scene, or None."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    p = sample_mesh_problem(seed)
    if p is None or plate_count(p) < 2:
        return None
    ho = held_out(_things()[p["descriptors"]["file_id"]])
    if (split == "train" and ho) or (split == "held_out" and not ho):
        return None
    if upright and p["descriptors"]["mount"] != "upright":
        return None
    return p


# ---------------------------------------------------------------------------------------------- transforms
def rigid_rotate(problem: dict, Rot: np.ndarray) -> dict:
    """The whole scene rotated about the origin: host pose, every feature and every extra shape."""
    out = copy.deepcopy(problem)
    sc = out["scene"]
    for s in sc["shapes"]:
        s["center"] = (Rot @ np.asarray(s["center"], float)).tolist()
        if "rotation_matrix" in s:
            s["rotation_matrix"] = (Rot @ np.asarray(s["rotation_matrix"], float)).tolist()
    for f in sc["features"]:
        f["center"] = (Rot @ np.asarray(f["center"], float)).tolist()
        for key in ("normal", "tangent"):
            if key in f:
                f[key] = (Rot @ np.asarray(f[key], float)).tolist()
    return out


def fits_grid(problem: dict, extra: np.ndarray | None = None) -> bool:
    """Whole part inside the reconstruction grid (F1, F3, F4; F2 checks only y and z)."""
    V = host_vertices(problem)
    if extra is not None:
        V = np.vstack([V, extra])
    return bool(np.all(np.abs(V) <= GRID_HALF))


# ---------------------------------------------------------------------------------------------- F1
@lru_cache(maxsize=1)
def steel_mu_ref() -> float:
    """mu of Fe at the reference energy of the polychromatic spectrum, in 1/mm."""
    from .poly import mu_ref

    return mu_ref("Fe")


@lru_cache(maxsize=None)
def block_thickness(transmission: float) -> float:
    """Radial thickness (mm) whose spectral transmission through Fe equals the level."""
    from scipy.optimize import brentq

    from .poly import spectral_transmission

    if transmission >= 1.0:
        return 0.0
    return float(brentq(lambda t: spectral_transmission(t) - transmission, 1e-4, 200.0, xtol=1e-9))


def occlusion(problem: dict, level: int) -> dict | None:
    """F1: steel block on one side; None if the block would leave the reconstruction grid."""
    T = LEVELS["F1"][level]
    out = copy.deepcopy(problem)
    out["family"], out["level"], out["factor"] = "F1", level, T
    rng = np.random.default_rng([problem["seed"], 11])
    az = float(rng.uniform(0.0, 360.0))
    out["block_azimuth_deg"] = az
    if T >= 1.0:
        out["block"] = None
        return out if fits_grid(out) else None
    V = host_vertices(problem)
    a = np.deg2rad(az)
    d = np.array([np.cos(a), np.sin(a), 0.0])
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(V[:, 1], V[:, 0]) - a)))))
    sector = V[ang <= BLOCK_SPAN_DEG / 2 + 10.0]
    r_in = float((sector[:, :2] @ d[:2]).max()) + BLOCK_GAP
    t = block_thickness(T)
    chord = 2.0 * r_in * np.tan(np.deg2rad(BLOCK_SPAN_DEG / 2))
    z0, z1 = float(V[:, 2].min()) - 1.0, float(V[:, 2].max()) + 1.0
    centre = (r_in + t / 2) * d + np.array([0.0, 0.0, (z0 + z1) / 2])
    box = {"name": "blocker_0", "kind": "box", "center": centre.tolist(), "size": [t, chord, z1 - z0],
           "rotation_deg": [0.0, 0.0, az], "mu": float(-np.log(T) / t), "mu_ref": steel_mu_ref()}
    out["scene"]["shapes"].append(box)
    out["block"] = {"thickness_mm": t, "inner_radius_mm": r_in, "chord_mm": chord, "height_mm": z1 - z0}
    u = np.array([-d[1], d[0], 0.0])
    corners = np.array([centre + sx * t / 2 * d + sy * chord / 2 * u + sz * (z1 - z0) / 2 * np.array([0, 0, 1.0])
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return out if fits_grid(out, corners) else None


# ---------------------------------------------------------------------------------------------- F3
def tilt(problem: dict, level: int) -> dict | None:
    """F3: the upright part re-mounted with its build direction tilted by the level angle."""
    beta = LEVELS["F3"][level]
    rng = np.random.default_rng([problem["seed"], 12])
    alpha = float(rng.uniform(0.0, 360.0))
    axis = np.array([np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha)), 0.0])
    out = rigid_rotate(problem, rotation_about(axis, beta))
    out["family"], out["level"], out["factor"] = "F3", level, beta
    return out if fits_grid(out) else None


# ---------------------------------------------------------------------------------------------- F4
def conflict(problem: dict, level: int) -> dict | None:
    """F4: existing contour defects removed; one contour stack of two plates on a surface whose normal makes
    the level angle with the build direction. None if the part has no such surface with room for it."""
    gamma = LEVELS["F4"][level]
    out = copy.deepcopy(problem)
    out["family"], out["level"], out["factor"] = "F4", level, gamma
    sc = out["scene"]
    sc["features"] = [f for f in sc["features"] if f.get("origin") != "contour"]
    h = sc["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    R, c = np.asarray(h["rotation_matrix"], float), np.asarray(h["center"], float)
    place = _Placer(f, R, c)
    for ft in sc["features"]:
        place.taken.append(np.vstack([np.asarray(p["center"], float)[None, :] for p in expand_spec(ft)]))
    rng = np.random.default_rng([problem["seed"], 13, level])
    width = float(rng.uniform(0.6, 1.2))
    extent = float(rng.uniform(4.0, 8.0))
    for attempt in range(120):
        local = f.sample_interior(512, rng, min_depth=0.4 + width)
        dep = -f.sdf_at(local)
        local = local[(dep >= 0.4 + 0.5 * width) & (dep <= 3.0)]
        if len(local) == 0:
            continue
        nl = f.normal(local)
        ang = np.degrees(np.arccos(np.clip(np.abs(nl[:, 2]), 0, 1)))
        ok = np.abs(ang - gamma) <= CONFLICT_TOL_DEG
        if not ok.any():
            continue
        p, n_world = local[ok][0], R @ nl[ok][0]
        spec = {"name": "lof_contour_0", "kind": "layer_stack", "center": place.to_world(p)[0].tolist(),
                "normal": n_world.tolist(), "tangent": _perp(n_world, rng).tolist(), "count": 2, "spacing": 1.6,
                "width": width, "extent": [extent, 0.8 * extent], "mu": 0.0,
                "seed": int(problem["seed"] * 10 + 6), "origin": "contour"}
        if place.accept(spec, 0.4):
            sc["features"].append(spec)
            out["contour_angle_deg"] = float(ang[ok][0])
            return out if fits_grid(out) else None
    return None


# ---------------------------------------------------------------------------------------------- F2
FOV_MM = 256 * 0.5 * 500.0 / 900.0      # detector width at the isocentre, 71.1 mm
MESH_OUT = "bench_meshes"   # inside the mesh cache


def oversize(problem: dict, level: int) -> dict | None:
    """F2: longest horizontal axis along x, stretched to level x field of view. None if a defect no longer fits."""
    factor = LEVELS["F2"][level]
    V = host_vertices(problem)
    xy = V[:, :2] - V[:, :2].mean(0)
    w, vec = np.linalg.eigh(xy.T @ xy)
    a = vec[:, -1]
    turned = rigid_rotate(problem, rotation_about([0, 0, 1], -np.degrees(np.arctan2(a[1], a[0]))))
    V = host_vertices(turned)
    s = factor * FOV_MM / float(np.ptp(V[:, 0]))
    if s < 1.0:
        return None
    S_ = np.diag([s, 1.0, 1.0])
    Vs = V @ S_
    shift = -0.5 * (Vs.min(0) + Vs.max(0))
    Vs = Vs + shift
    _, F = load_mesh(turned["scene"]["shapes"][0]["mesh_file"])
    rel = f"{MESH_OUT}/F2_{problem['seed']}_{level}.npz"
    path = cache_dir() / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez_compressed(path, vertices=Vs, facets=F)
    out = copy.deepcopy(turned)
    out["build_direction"] = build_direction(turned).tolist()
    sc = out["scene"]
    sc["shapes"][0].update({"mesh_file": rel, "mesh_scale": 1.0, "center": [0.0, 0.0, 0.0],
                            "rotation_matrix": np.eye(3).tolist()})
    move = lambda x: (np.asarray(x, float) @ S_ + shift).tolist()  # noqa: E731
    for sh in sc["shapes"][1:]:
        sh["center"] = move(sh["center"])
    for ft in sc["features"]:
        ft["center"] = move(ft["center"])
    f = field(rel, 1.0)
    place = _Placer(f, np.eye(3), np.zeros(3))
    for ft in sc["features"]:
        if ft["kind"] == "layer_stack":
            ok = place.accept(ft, 0.8 if ft.get("origin") == "layer" else 0.4)
        else:
            ok = place.accept_points(np.array([q["center"] for q in expand_spec(ft)]), 0.5)
        if not ok:
            return None
    # scored plates must lie wholly inside the reconstructed middle part or wholly outside it, and at least two
    # must lie inside, so the region of interest always holds defects to score
    inside = 0
    for ft in sc["features"]:
        if ft["kind"] != "layer_stack":
            continue
        for prim in expand_spec(ft):
            xs = np.asarray(prim["center"])[0] + np.array([-1, 1]) * 0.5 * float(np.max(prim["size"]))
            if np.all(np.abs(xs) <= GRID_HALF - 1.0):
                inside += 1
            elif np.any(np.abs(xs) < GRID_HALF + 2.0):
                return None
    if inside < 2:
        return None
    out["family"], out["level"], out["factor"] = "F2", level, factor
    out["plates_in_roi"] = inside
    out["length_mm"] = float(np.ptp(Vs[:, 0]))
    Vc = Vs[np.abs(Vs[:, 0]) <= GRID_HALF]
    return out if np.all(np.abs(Vs[:, 1:]) <= GRID_HALF) and len(Vc) else None


MAKERS = {"F1": occlusion, "F2": oversize, "F3": tilt, "F4": conflict}


def family_scenes(seed: int, family: str, split: str = "train") -> list[dict] | None:
    """All four levels of one family for one seed, or None if the seed gives no base scene or any level is
    impossible (block outside the grid, no surface of the right angle, defect cut by the stretch...)."""
    family = _key(family)
    base = base_problem(seed, upright=(family == "F3"), split=split)
    if base is None:
        return None
    out = [MAKERS[family](base, L) for L in range(4)]
    return None if any(o is None for o in out) else out


def _key(family: str) -> str:
    if family in MAKERS:
        return family
    inv = {v: k for k, v in NAMES.items()}
    if family in inv:
        return inv[family]
    raise KeyError(f"unknown family {family!r}; use one of {FAMILIES} or {tuple(NAMES.values())}")


def find_seeds(family: str, n: int, start: int = 0, split: str = "train", max_tries: int = 100000) -> list[int]:
    """The first ``n`` seeds from ``start`` on that give a complete family (about one seed in 40 for F2)."""
    out, seed = [], start
    while len(out) < n and seed < start + max_tries:
        if family_scenes(seed, family, split) is not None:
            out.append(seed)
        seed += 1
    return out
