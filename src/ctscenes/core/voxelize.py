from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .scene import Scene


def voxelize_scene(
    scene: Scene,
    grid_shape: tuple[int, int, int] = (96, 96, 96),
    voxel_size: float = 2.0,
    supersample: int = 1,
) -> np.ndarray:
    """Rasterize the scene to a mu volume.

    Shapes are painted in priority order, so voids carve out their host material.
    ``supersample`` > 1 averages over s^3 sub-positions per voxel, which is required
    for sub-voxel features: a 0.35 mm crack on a 0.5 mm grid is invisible to binary
    rasterization but survives as a partial-volume mu deficit.
    """
    if any(axis <= 0 for axis in grid_shape):
        raise ValueError("grid_shape values must be positive.")
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive.")
    if supersample < 1:
        raise ValueError("supersample must be at least 1.")

    ordered = sorted(enumerate(scene.shapes), key=lambda item: (item[1].priority, item[0]))
    accumulator = np.zeros(grid_shape, dtype=np.float32)
    if not ordered:
        return accumulator

    # Shapes usually occupy a small part of the grid. Rasterizing each one only inside
    # its own bounding box, and the supersampling buffer only inside the union box,
    # is what makes a 384^3 export with supersampling tractable at all.
    boxes = {index: shape.world_aabb() for index, shape in ordered}
    lower = np.min([box[0] for box in boxes.values()], axis=0)
    upper = np.max([box[1] for box in boxes.values()], axis=0)
    union = _index_window(lower, upper, grid_shape, voxel_size)
    if union is None:
        return accumulator
    (i0, i1), (j0, j1), (k0, k1) = union

    window_shape = (i1 - i0, j1 - j0, k1 - k0)
    buffer = np.zeros(window_shape, dtype=np.float32)
    total = np.zeros(window_shape, dtype=np.float32)
    offsets = (np.arange(supersample, dtype=np.float64) + 0.5) / supersample - 0.5

    for dx in offsets:
        for dy in offsets:
            for dz in offsets:
                buffer.fill(0.0)
                for index, shape in ordered:
                    window = _index_window(*boxes[index], grid_shape, voxel_size)
                    if window is None:
                        continue
                    (a0, a1), (b0, b1), (c0, c1) = window
                    points = _coordinate_points(
                        (a1 - a0, b1 - b0, c1 - c0), voxel_size, (dx, dy, dz), (a0, b0, c0), grid_shape
                    )
                    local = shape.contains(points)
                    view = buffer[a0 - i0 : a1 - i0, b0 - j0 : b1 - j0, c0 - k0 : c1 - k0]
                    view[local] = np.float32(shape.mu)
                total += buffer

    accumulator[i0:i1, j0:j1, k0:k1] = total / np.float32(supersample**3)
    return accumulator


def _index_window(lower, upper, grid_shape, voxel_size):
    """Inclusive-exclusive voxel index range covering a world bounding box."""
    windows = []
    for axis in range(3):
        n = grid_shape[axis]
        origin = -(n - 1) / 2.0 * voxel_size
        start = int(np.floor((lower[axis] - origin) / voxel_size)) - 1
        stop = int(np.ceil((upper[axis] - origin) / voxel_size)) + 2
        start, stop = max(0, start), min(n, stop)
        if stop <= start:
            return None
        windows.append((start, stop))
    return tuple(windows)


def save_voxelized_scene(
    scene: Scene,
    out_dir: Path,
    grid_shape: tuple[int, int, int] = (96, 96, 96),
    voxel_size: float = 2.0,
    supersample: int = 1,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    volume = voxelize_scene(scene, grid_shape=grid_shape, voxel_size=voxel_size, supersample=supersample)
    npy_path = out_dir / "scene_mu_volume.npy"
    metadata_path = out_dir / "scene_mu_volume_metadata.json"
    np.save(npy_path, volume)
    metadata = {
        "file": str(npy_path),
        "shape": list(volume.shape),
        "voxel_size": voxel_size,
        "supersample": supersample,
        "value": "linear attenuation mu",
        "dtype": str(volume.dtype),
        "axis_order": "x,y,z",
        "materials": [
            {
                "name": shape.name,
                "material": shape.material,
                "mu": shape.mu,
                "kind": shape.kind,
                "priority": shape.priority,
            }
            for shape in scene.shapes
        ],
        "features": [
            {"name": feature.name, "kind": feature.kind, "shapes": list(feature.shape_names)}
            for feature in scene.features
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _coordinate_points(
    grid_shape: tuple[int, int, int],
    voxel_size: float,
    offset: tuple[float, float, float],
    start: tuple[int, int, int] = (0, 0, 0),
    full_shape: tuple[int, int, int] | None = None,
) -> np.ndarray:
    full = full_shape if full_shape is not None else grid_shape
    axes = [
        (np.arange(begin, begin + n, dtype=np.float64) - (total - 1) / 2.0 + shift) * voxel_size
        for n, shift, begin, total in zip(grid_shape, offset, start, full)
    ]
    grids = np.meshgrid(*axes, indexing="ij")
    return np.stack(grids, axis=-1)
