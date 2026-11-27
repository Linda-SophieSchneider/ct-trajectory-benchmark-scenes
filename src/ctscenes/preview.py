"""Preview figure of the four levels of a family: an axial and a vertical slice through the defects."""

from __future__ import annotations

import numpy as np

from .core.scene import Scene
from .core.voxelize import voxelize_scene
from .families import NAMES, UNITS
from .sim import NPIX, PIX, SDD, SID

VOX = 0.25


def _slices(problem: dict, centre: np.ndarray, half_xy: float, half_z: float):
    sc = Scene.from_dict(problem["scene"])
    nxy, nz = int(2 * half_xy / VOX), int(2 * half_z / VOX)
    # axial slice: one voxel thick at z = centre z; vertical slice at y = centre y
    shift = lambda s, c: dict(s, center=(np.asarray(s["center"]) - c).tolist())  # noqa: E731
    out = []
    for c, shape in ((np.array([0, 0, centre[2]]), (nxy, nxy, 1)), (np.array([0, centre[1], 0]), (nxy, 1, nz))):
        d = dict(problem["scene"])
        d = {**d, "shapes": [shift(s, c) for s in d["shapes"]], "features": [shift(f, c) for f in d["features"]]}
        out.append(voxelize_scene(Scene.from_dict(d), shape, VOX, 2))
    return out[0][:, :, 0].T, out[1][:, 0, :].T, sc


def family_figure(levels: list[dict], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fam = levels[0]["family"]
    feats = [f for f in levels[0]["scene"]["features"] if f["kind"] == "layer_stack"]
    centre = np.asarray(feats[0]["center"], float) if feats else np.zeros(3)
    half_xy = 30.0 if fam != "F2" else max(30.0, levels[-1]["length_mm"] / 2 + 3)
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.2 if fam != "F2" else 5.0), layout="constrained",
                           gridspec_kw={"height_ratios": [1, 1]})
    vmax = 1.6 * float(levels[0]["scene"]["shapes"][0]["mu"])   # host grey, steel saturated, voids black
    imgs = [_slices(p, centre, half_xy, 30.0)[:2] for p in levels]
    fov = NPIX * PIX * SID / SDD / 2
    for L, (p, (a, v)) in enumerate(zip(levels, imgs)):
        for r, img, ext in ((0, a, [-half_xy, half_xy, -half_xy, half_xy]), (1, v, [-half_xy, half_xy, -30, 30])):
            ax[r, L].imshow(img, origin="lower", cmap="gray", vmin=0, vmax=vmax, extent=ext, interpolation="nearest")
            ax[r, L].set_xticks([]), ax[r, L].set_yticks([])
        ax[0, L].add_patch(plt.Circle((0, 0), fov, fill=False, ls="--", lw=0.8, color="tab:orange"))
        if fov < half_xy:
            for x in (-fov, fov):
                ax[1, L].axvline(x, ls="--", lw=0.8, color="tab:orange")
        ax[0, L].set_xlim(-half_xy, half_xy), ax[0, L].set_ylim(-half_xy, half_xy)
        ax[1, L].set_xlim(-half_xy, half_xy), ax[1, L].set_ylim(-30, 30)
        ax[0, L].set_title(f"level {L}: {p['factor']:g}", fontsize=10)
    ax[0, 0].set_ylabel("axial slice")
    ax[1, 0].set_ylabel("vertical slice")
    fig.suptitle(f"{fam} {NAMES[fam].replace('_', ' ')} ({UNITS[fam]}), seed {levels[0]['seed']}; "
                 "dashed: field of view", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- 3D overview
def _box_faces(center, size, R):
    c, h, R = np.asarray(center, float), 0.5 * np.asarray(size, float), np.asarray(R, float)
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    P = (s * h) @ R.T + c
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [P[list(i)] for i in idx]


def _draw(ax, problem: dict, max_faces: int = 9000):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from .core.defects import expand_spec
    from .core.meshhost import field, load_mesh
    from .families import build_direction

    h = problem["scene"]["shapes"][0]
    f = field(h["mesh_file"], h["mesh_scale"])
    _, F = load_mesh(h["mesh_file"])
    V = f.vertices @ np.asarray(h["rotation_matrix"]).T + np.asarray(h["center"])
    if len(F) > max_faces:
        F = F[np.random.default_rng(0).choice(len(F), max_faces, replace=False)]
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.45 + 0.45 * np.abs(n @ np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75]))
    ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[np.repeat(shade[:, None], 3, 1) * [0.75, 0.8, 0.9],
                                                          np.full(len(tri), 0.18)], linewidths=0))
    for s in problem["scene"]["shapes"][1:]:
        if s["kind"] == "box":
            from .core.geometry import euler_rotation_xyz

            R = s.get("rotation_matrix") or euler_rotation_xyz(s.get("rotation_deg", [0, 0, 0]))
            ax.add_collection3d(Poly3DCollection(_box_faces(s["center"], s["size"], R), facecolors=(0.3, 0.3, 0.33, 0.45),
                                                 edgecolors="k", linewidths=0.3))
    for ft in problem["scene"]["features"]:
        col = (0.85, 0.15, 0.1, 0.95) if ft.get("origin") != "contour" else (0.1, 0.45, 0.9, 0.95)
        for prim in expand_spec(ft):
            if prim["kind"] == "box":
                ax.add_collection3d(Poly3DCollection(_box_faces(prim["center"], prim["size"], prim["rotation_matrix"]),
                                                     facecolors=col, linewidths=0))
            else:
                ax.scatter(*np.asarray(prim["center"]), s=4, c=[col[:3]])
    b = build_direction(problem)
    ax.quiver(0, 0, 0, *(18 * b), color="tab:green", linewidth=1.5, arrow_length_ratio=0.15)


def overview_figure(cases: dict, path) -> None:
    """Rows: families; columns: level 0 and level 3. ``cases`` maps family -> its four level problems."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = list(cases)
    fig = plt.figure(figsize=(3.0 * len(fams), 6.0), layout="constrained")
    for j, fam in enumerate(fams):
        lv = cases[fam]
        from .families import host_vertices

        half = 1.02 * max(float(np.abs(host_vertices(p)).max()) for p in lv)
        for p in lv:
            for sh in [x for x in p["scene"]["shapes"][1:] if "size" in x]:
                half = max(half, float(np.abs(sh["center"]).max() + 0.5 * max(sh["size"])))
        for i, L in enumerate((0, 3)):
            ax = fig.add_subplot(2, len(fams), i * len(fams) + j + 1, projection="3d")
            _draw(ax, lv[L])
            ax.set_xlim(-half, half), ax.set_ylim(-half, half), ax.set_zlim(-half, half)
            ax.set_box_aspect((1, 1, 1), zoom=1.35)
            ax.set_axis_off()
            ax.view_init(elev=18, azim=-60)
            ax.set_title(f"{fam} {NAMES[fam].replace('_', ' ')}\nlevel {L}: {lv[L]['factor']:g}", fontsize=9)
    fig.suptitle("red: layer defects   blue: contour defects   grey: steel block   green: build direction",
                 fontsize=9)
    fig.savefig(path, dpi=140)
    plt.close(fig)
