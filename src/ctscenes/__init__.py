"""ctscenes: CT scenes of real part geometries with controlled difficulty dials, for benchmarking trajectory
(view) planning in cone-beam CT.

    import ctscenes
    levels = ctscenes.generate("occlusion", seed=190012)   # four scenes, one per level
    vol = ctscenes.voxelize(levels[3])                      # (z, y, x) attenuation volume in 1/mm
"""

from __future__ import annotations

import json
from pathlib import Path

from .families import FAMILIES, LEVELS, NAMES, UNITS, family_scenes, find_seeds, held_out

__version__ = "0.1.0"
__all__ = ["FAMILIES", "LEVELS", "NAMES", "UNITS", "generate", "find_seeds", "held_out", "voxelize", "save", "load"]


def generate(family: str, seed: int, split: str = "train") -> list[dict] | None:
    """The four levels of ``family`` (``"F1"``..``"F4"`` or ``"occlusion"``, ``"oversize"``, ``"remount_tilt"``,
    ``"contour_angle"``) for one seed, or None if this seed gives no complete family."""
    return family_scenes(seed, family, split)


def voxelize(problem: dict, fine: bool = False):
    """Ground-truth attenuation volume (z, y, x) in 1/mm on the 208^3 reconstruction grid, or on the finer
    projection grid with ``fine=True``."""
    from . import sim

    if fine:
        return sim.volumes(problem)["mono"]
    return sim.volume_zyx(problem["scene"])


def save(problem: dict, path) -> None:
    Path(path).write_text(json.dumps(problem, indent=1))


def load(path) -> dict:
    return json.loads(Path(path).read_text())
