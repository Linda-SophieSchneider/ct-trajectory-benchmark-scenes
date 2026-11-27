from __future__ import annotations

from typing import Any


MATERIALS: dict[str, dict[str, Any]] = {
    "polymer": {"label": "Polymer / low density", "mu": 0.018},
    "aluminum": {"label": "Aluminum / light metal", "mu": 0.075},
    "ceramic": {"label": "Ceramic / medium dense", "mu": 0.12},
    "steel": {"label": "Steel / dense metal", "mu": 0.18},
    "titanium": {"label": "Titanium / very dense", "mu": 0.22},
    "custom_dense": {"label": "Custom dense blocker", "mu": 0.28},
}


def material_mu(material: str | None, fallback: float = 0.0) -> float:
    if not material:
        return fallback
    return float(MATERIALS.get(material, {}).get("mu", fallback))


def material_options() -> list[dict[str, Any]]:
    return [{"name": name, **data} for name, data in MATERIALS.items()]
