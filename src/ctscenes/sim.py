"""Voxelization, cone-beam projection with noise, and SART reconstruction.

Projection and reconstruction use ``diffct-mlx`` (>= 3), on Apple silicon through MLX and on NVIDIA GPUs through
its torch backend; the code is the same on both. Voxelization needs only numpy and scipy.

Geometry: point source at 500 mm from the isocentre, flat detector at 900 mm, 256 x 256 pixels of 0.5 mm. The
reconstruction grid is 208^3 voxels of 0.278 mm (+-28.9 mm). Projection data are computed on a grid twice as fine
with a different projector (Siddon) than the reconstruction (footprint), which mitigates the inverse crime.
Noise is Poisson on 1e5 unattenuated photons per pixel; scatter, blur and electronic noise are not modelled.
"""

from __future__ import annotations

import numpy as np

from .core.detector import DetectorSpec
from .core.scene import Scene
from .core.voxelize import voxelize_scene

SPEC = DetectorSpec()
SID, SDD = SPEC.source_distance, SPEC.detector_distance
NPIX, PIX = SPEC.pixels, SPEC.pixel_size
VOXEL = PIX * SID / SDD                  # reconstruction voxel at the isocentre (mm)
RECO_N = 208                             # cubic reconstruction grid, +-28.9 mm
PROJ_VOXEL = VOXEL / 2.0                 # finer grid for the projection data
PROJ_SHAPE_XYZ = (416, 416, 416)         # +-29.1 mm, holds every part and block of the families
SUPERSAMPLE = 2
I0 = 1.0e5
COARSE = 4                               # voxel factor of the coarse pass for oversize parts


def _backend():
    try:
        from diffct_mlx.backend import active
    except ImportError as e:  # pragma: no cover
        raise ImportError("projection and reconstruction need diffct-mlx >= 3: pip install 'ctscenes[mlx]' or "
                          "'ctscenes[cuda]'") from e
    return active


# ---------------------------------------------------------------------------------------------- volumes
def volume_zyx(scene: Scene | dict, shape_xyz=(RECO_N,) * 3, voxel: float = VOXEL,
               supersample: int = SUPERSAMPLE) -> np.ndarray:
    """Attenuation volume (1/mm), indexed (z, y, x), centred on the isocentre."""
    scene = Scene.from_dict(scene) if isinstance(scene, dict) else scene
    return np.ascontiguousarray(voxelize_scene(scene, shape_xyz, voxel, supersample).transpose(2, 1, 0))


def proj_shape(problem: dict) -> tuple[int, int, int]:
    """Projection grid (x, y, z); oversize scenes extend x over the whole stretched part."""
    if problem.get("family") != "F2":
        return PROJ_SHAPE_XYZ
    nx = 2 * int(np.ceil((problem["length_mm"] / 2 + 2.0) / PROJ_VOXEL))
    return max(nx, PROJ_SHAPE_XYZ[0]), PROJ_SHAPE_XYZ[1], PROJ_SHAPE_XYZ[2]


def volumes(problem: dict, poly: bool = False) -> dict:
    """Fine projection volumes: ``{"mono": vol}`` or one volume per material class for polychromatic data."""
    from . import poly as P

    sc, shape = problem["scene"], proj_shape(problem)
    if not poly:
        return {"mono": volume_zyx(sc, shape, PROJ_VOXEL)}
    return {c: volume_zyx(d, shape, PROJ_VOXEL) for c, d in P.class_scenes(sc).items()}


# ---------------------------------------------------------------------------------------------- operators
def geometry(sources: np.ndarray):
    """(source, detector centre, u, v) per view as float64 arrays; the detector faces the isocentre."""
    src = np.atleast_2d(np.asarray(sources, dtype=np.float64))
    n = -src / np.linalg.norm(src, axis=1, keepdims=True)
    det = src + SDD * n
    u = np.cross(np.array([0.0, 0.0, 1.0]), n)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    return src, det, u, v


def operators(sources, volume_shape_zyx, voxel: float, mode: str = "footprint"):
    """Single-view forward and back projectors of diffct-mlx."""
    import diffct_mlx as d

    act = _backend()
    G = [act.as_array(a.astype(np.float32)) for a in geometry(sources)]
    fwd, back, _ = d.make_cone_3d_operators(*G, volume_shape=tuple(volume_shape_zyx), detector_shape=(NPIX, NPIX),
                                            du=PIX, dv=PIX, voxel_spacing=voxel, projector_mode=mode)
    return fwd, back


def line_integrals(volume_zyx_: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Noise-free line integrals (views, u, v) of a fine projection volume."""
    act = _backend()
    fwd, _ = operators(sources, volume_zyx_.shape, PROJ_VOXEL, mode="siddon")
    vol = act.as_array(np.ascontiguousarray(volume_zyx_, dtype=np.float32))
    return np.stack([np.asarray(act.to_numpy(fwd(vol, i)), np.float64) for i in range(len(sources))])


def projections(vols: dict, sources: np.ndarray, rng: np.random.Generator | None, poly: bool = False,
                photons: float = I0) -> list:
    """Linearized noisy projections, one float32 (u, v) array per view. ``rng=None`` gives noise-free data."""
    if poly:
        from . import poly as P

        return P.project_poly({c: line_integrals(v, sources) for c, v in vols.items()}, rng, photons)
    lines = line_integrals(vols["mono"], sources)
    if rng is not None:
        lines = -np.log(np.maximum(rng.poisson(photons * np.exp(-lines)), 1) / photons)
    return [x.astype(np.float32) for x in lines]


def reconstruct(proj: list, sources: np.ndarray, iterations: int = 40, seed: int = 0) -> np.ndarray:
    """SART on the 208^3 reconstruction grid, (z, y, x)."""
    import diffct_mlx as d

    act = _backend()
    shape = (RECO_N,) * 3
    fwd, back = operators(sources, shape, VOXEL)
    params = d.SARTParameters(volume_shape=shape, iteration_count=int(iterations), projection_order_seed=seed)
    rec = d.run_sart([act.as_array(np.asarray(p, np.float32)) for p in proj], fwd, back, params, show_progress=False)
    return np.asarray(act.to_numpy(rec), dtype=np.float32)


def reconstruct_roi(proj: list, sources: np.ndarray, length_mm: float, iterations: int = 40) -> np.ndarray:
    """For parts longer than the grid: coarse SART over the whole part, its part outside the central cube
    projected and subtracted from the data, then the fine SART in the cube."""
    import diffct_mlx as d

    act = _backend()
    cv = COARSE * VOXEL
    half_c = RECO_N // COARSE // 2
    nxc = max(2 * int(np.ceil((length_mm / 2 + 2) / cv)), 2 * half_c)
    cshape = (RECO_N // COARSE, RECO_N // COARSE, nxc)
    params = d.SARTParameters(volume_shape=cshape, iteration_count=iterations, projection_order_seed=0)
    fwd, back = operators(sources, cshape, cv)
    data = [act.as_array(np.asarray(p, np.float32)) for p in proj]
    coarse = np.asarray(act.to_numpy(d.run_sart(data, fwd, back, params, show_progress=False)), np.float32)
    cx = nxc // 2
    coarse[:, :, cx - half_c:cx + half_c] = 0.0
    ext = act.as_array(coarse)
    corr = [(np.asarray(proj[i], np.float64) - np.asarray(act.to_numpy(fwd(ext, i)), np.float64)).astype(np.float32)
            for i in range(len(sources))]
    return reconstruct(corr, sources, iterations)
