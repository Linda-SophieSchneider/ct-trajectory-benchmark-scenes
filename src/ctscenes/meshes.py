"""Host meshes: 474 technical models from Thingi10K, fetched on demand and checked by SHA-256.

The meshes are not part of this package. Each has its own license (most Creative Commons, some non-commercial,
a few GPL); :func:`attribution` lists title, author and license of every model a scene uses.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .core.mesh_instances import manifest
from .core.meshhost import cache_dir


def _entry(file_id: int) -> dict:
    for e in manifest():
        if int(e["file_id"]) == int(file_id):
            return e
    raise KeyError(f"file_id {file_id} is not in the mesh manifest")


def fetch(file_id: int, force: bool = False) -> Path:
    """Download one mesh into the cache (``$CTSCENES_DATA`` or ``~/.cache/ctscenes``) and verify it."""
    e = _entry(file_id)
    dest = cache_dir() / e["mesh_file"]
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        with urllib.request.urlopen(e["source"], timeout=60) as r:
            shutil.copyfileobj(r, tmp)
    digest = hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest()
    if digest != e["sha256"]:
        Path(tmp.name).unlink()
        raise IOError(f"SHA-256 mismatch for mesh {file_id}: got {digest}")
    Path(tmp.name).replace(dest)
    return dest


def fetch_all(progress: bool = True) -> int:
    """Download every mesh of the manifest (about 170 MB). Returns the number fetched."""
    n = 0
    entries = manifest()
    for i, e in enumerate(entries):
        if not (cache_dir() / e["mesh_file"]).exists():
            fetch(e["file_id"])
            n += 1
        if progress and (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(entries)}")
    return n


def attribution(problem: dict) -> dict:
    """Title, author, license and source of the host model of a scene."""
    e = _entry(problem["descriptors"]["file_id"])
    return {k: e[k] for k in ("name", "author", "license", "thing_id", "file_id", "source")}
