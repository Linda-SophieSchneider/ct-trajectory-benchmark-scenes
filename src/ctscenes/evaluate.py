"""Scoring a reconstruction, and the full pipeline from a family to scores.

The score of a defect member is its contrast against a 1 mm shell of sound host material around it,
``(mean(shell) - mean(core)) / mu_host``: 1 for a perfectly resolved void, 0 for an invisible one. Per scene:

* ``C_plates``: weighted mean contrast of the planar defects (layer and contour plates), the primary score;
* ``C_pores``: the same for the pore cluster, if any;
* ``C_worst_plate``: the worst plate;
* ``nrmse_host``: RMS error inside sound host material, relative to mu_host.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import sim as S
from .core.planning import build_units, extract_members
from .core.scene import Scene

SHELL_MM = 1.0
STREAM = 6
FAMILY_INDEX = {"F1": 1, "F2": 2, "F3": 3, "F4": 4}


@dataclass(frozen=True)
class MemberMasks:
    name: str
    feature: str
    weight: float
    window: tuple
    core: np.ndarray    # bool, window-local
    shell: np.ndarray   # bool, window-local


def _grid_points(shape_zyx, voxel: float, window) -> np.ndarray:
    axes = [(np.arange(a0, a1) - (n - 1) / 2.0) * voxel for (a0, a1), n in zip(window, shape_zyx)]
    zz, yy, xx = np.meshgrid(*axes, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1)


def _window(center: np.ndarray, radius: float, shape_zyx, voxel: float):
    win = []
    for axis_world, n in zip((2, 1, 0), shape_zyx):
        c = center[axis_world] / voxel + (n - 1) / 2.0
        r = radius / voxel
        win.append((max(0, int(np.floor(c - r)) - 1), min(n, int(np.ceil(c + r)) + 2)))
    return tuple(win)


def member_masks(scene: Scene | dict) -> tuple[list[MemberMasks], np.ndarray, float]:
    """Core and shell masks of every defect member on the reconstruction grid, the host interior without
    voids, and mu of the host."""
    from scipy.ndimage import distance_transform_edt

    scene = Scene.from_dict(scene) if isinstance(scene, dict) else scene
    N, vox = S.RECO_N, S.VOXEL
    shape = (N,) * 3
    host = scene.shapes[0]
    lookup = {s.name: s for s in scene.shapes}
    members = extract_members(scene)
    units = build_units(scene)
    weights = units.weights[: units.n_defect] / units.weights[: units.n_defect].sum()
    void_names = {m.name for m in members}
    others = [s for s in scene.shapes[1:] if s.name not in void_names]

    pts = _grid_points(shape, vox, ((0, N),) * 3).reshape(-1, 3)
    in_host = host.contains(pts).reshape(shape)
    any_void = np.zeros(shape, bool)
    for name in void_names:
        any_void |= lookup[name].contains(pts).reshape(shape)
    any_other = np.zeros(shape, bool)
    for s in others:
        any_other |= s.contains(pts).reshape(shape)

    out = []
    for m, w in zip(members, weights):
        sm = lookup[m.name]
        lo, hi = sm.world_aabb()
        radius = float(np.max(np.abs(np.asarray(hi) - np.asarray(lo)))) / 2.0 + SHELL_MM + vox
        win = _window(np.asarray(m.center), radius, shape, vox)
        local = _grid_points(shape, vox, win)
        core = sm.contains(local.reshape(-1, 3)).reshape(local.shape[:3])
        sl = tuple(slice(a, b) for a, b in win)
        dist = distance_transform_edt(~core) * vox
        shell = (dist > 0) & (dist <= SHELL_MM) & in_host[sl] & ~any_void[sl] & ~any_other[sl]
        out.append(MemberMasks(m.name, m.feature, float(w), win, core, shell))
    return out, in_host & ~any_void, float(host.mu)


def contrasts(rec: np.ndarray, masks: list[MemberMasks], mu_host: float) -> np.ndarray:
    vals = []
    for mm in masks:
        local = rec[tuple(slice(a, b) for a, b in mm.window)]
        if mm.core.sum() == 0 or mm.shell.sum() == 0:
            vals.append(np.nan)
        else:
            vals.append((local[mm.shell].mean() - local[mm.core].mean()) / mu_host)
    return np.asarray(vals, float)


def scores(rec: np.ndarray, masks: list[MemberMasks], analysis_mask: np.ndarray, reference: np.ndarray,
           mu_host: float) -> dict:
    c = contrasts(rec, masks, mu_host)
    w = np.array([m.weight for m in masks])
    feats = [m.feature for m in masks]

    def wmean(sel):
        sel = np.asarray(sel) & np.isfinite(c)
        return float(np.sum(w[sel] * c[sel]) / np.sum(w[sel])) if sel.any() else float("nan")

    plates = np.array([f.startswith("lof") for f in feats])
    fp = plates & np.isfinite(c)
    nrmse = float(np.sqrt(np.mean((rec[analysis_mask] - reference[analysis_mask]) ** 2)) / mu_host)
    return {"C_plates": wmean(plates), "C_pores": wmean([f == "pores" for f in feats]),
            "C_worst_plate": float(c[fp].min()) if fp.any() else float("nan"),
            "nrmse_host": nrmse, "contrasts": c.tolist(), "members": [m.name for m in masks]}


class Scorer:
    """Ground truth of one scene on the reconstruction grid; call it with a reconstruction (z, y, x)."""

    def __init__(self, problem: dict):
        scene = Scene.from_dict(problem["scene"])
        self.masks, host_interior, self.mu = member_masks(scene)
        self.reference = S.volume_zyx(scene)
        self.analysis_mask = host_interior & np.isclose(self.reference, self.mu, rtol=1e-4)

    def __call__(self, rec: np.ndarray) -> dict:
        return scores(np.asarray(rec), self.masks, self.analysis_mask, self.reference, self.mu)


def run_family(levels: list[dict], budgets=(40, 80), methods=None, poly: bool = False, iterations: int = 40,
               emax: float = 35.0, log=print) -> dict:
    """Every level x budget x baseline of one family: plan, simulate, reconstruct, score. Needs a GPU backend.

    Noise is seeded by (seed, family, level, method, budget), so runs are reproducible and every method sees an
    independent noise draw.
    """
    from . import baselines as B
    from .features import features

    methods = tuple(methods or B.METHODS)
    fam, seed = levels[0]["family"], levels[0]["seed"]
    out = {"family": fam, "seed": seed, "budgets": list(budgets), "poly": poly, "iterations": iterations,
           "e_max": emax, "levels": {}}
    for L, prob in enumerate(levels):
        t0 = time.time()
        lv = {"factor": prob["factor"], "features": features(prob, emax), "budgets": {}}
        score = Scorer(prob)
        vols = S.volumes(prob, poly)
        models = None
        for k in budgets:
            views, models = B.plan_all(prob, int(k), emax, models)
            entry = {}
            for m in methods:
                mi = B.METHODS.index(m)
                rng = np.random.default_rng([seed, FAMILY_INDEX[fam], L, mi, int(k), STREAM])
                proj = S.projections(vols, views[m], rng, poly)
                rec = (S.reconstruct_roi(proj, views[m], prob["length_mm"], iterations) if fam == "F2"
                       else S.reconstruct(proj, views[m], iterations))
                entry[m] = {"sources": views[m].tolist(), "scores": score(rec)}
            lv["budgets"][str(k)] = entry
        lv["seconds"] = time.time() - t0
        out["levels"][str(L)] = lv
        if log:
            log(f"{fam} seed {seed} level {L} done in {lv['seconds']:.0f} s")
    return out
