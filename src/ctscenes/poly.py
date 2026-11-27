"""Polychromatic projections.

Tungsten Kramers spectrum at 120 kVp with 1 mm Al filtration, material classes host (Al), clutter (Fe) and
blocker (Fe). Every class keeps the scene's mu, read as mu at the reference energy E_ref (the spectrum's mean
energy), and scales with energy as (mu/rho)(E) / (mu/rho)(E_ref). One noise-free projection per class and view
set gives the polychromatic data exactly; Poisson noise is drawn on the counts and the result is linearized for
the host material only, so dense material leaves beam-hardening artefacts as in a real scanner.

Mass attenuation tables are frozen from xraydb in ``data/poly_tables.json``, so results are identical on every
machine. Scatter, detector blur and electronic noise are not modelled.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

KVP = 120.0
ENERGIES_KEV = np.arange(10.0, 120.0, 1.0)
FILTER_AL_MM = 1.0
MATERIAL = {"host": "Al", "clutter": "Fe", "blocker": "Fe"}
CLASSES = ("host", "clutter", "blocker")
LUT_STEP = 0.001


TABLES = Path(__file__).resolve().parent / "data" / "poly_tables.json"   # xraydb values, frozen


@lru_cache(maxsize=1)
def _tables() -> dict:
    return json.loads(TABLES.read_text())


def _mass_att(element: str, e_kev) -> np.ndarray:
    """(mu/rho) in cm^2/g, interpolated from the frozen xraydb table (0.1 keV steps), the same on every machine."""
    t = _tables()
    return np.interp(np.asarray(e_kev, float), t["energies_kev"], t["mass_att"][element])


def _density(element: str) -> float:
    return float(_tables()["density"][element])


@lru_cache(maxsize=None)
def spectrum() -> tuple[np.ndarray, float]:
    n = KVP / ENERGIES_KEV - 1.0
    n = n * np.exp(-_mass_att("Al", ENERGIES_KEV) * _density("Al") * FILTER_AL_MM / 10.0)
    s = n / n.sum()
    return s, float(np.sum(s * ENERGIES_KEV))


@lru_cache(maxsize=None)
def ratio(cls: str) -> np.ndarray:
    _, e_ref = spectrum()
    el = MATERIAL[cls]
    return _mass_att(el, ENERGIES_KEV) / float(_mass_att(el, [e_ref])[0])


def mu_ref(element: str) -> float:
    _, e_ref = spectrum()
    return float(_mass_att(element, [e_ref])[0] * _density(element) / 10.0)


def spectral_transmission(thickness_mm: float, element: str = "Fe") -> float:
    s, _ = spectrum()
    cls = "blocker" if element == "Fe" else "host"
    return float(np.sum(s * np.exp(-thickness_mm * mu_ref(element) * ratio(cls))))


def shape_class(name: str) -> str:
    if name == "host":
        return "host"
    if name.startswith("clutter_"):
        return "clutter"
    if name.startswith("blocker_"):
        return "blocker"
    raise ValueError(f"no material class for shape {name!r}")


def class_scenes(scene_dict: dict) -> dict:
    out = {}
    for cls in CLASSES:
        d = copy.deepcopy(scene_dict)
        for s in d["shapes"]:
            if shape_class(s["name"]) != cls:
                s["mu"] = 0.0
            elif "mu_ref" in s:
                s["mu"] = s["mu_ref"]   # physical mu at E_ref (the block); "mu" holds the effective mono value
        d["features"] = d["features"] if cls == "host" else []
        out[cls] = d
    return out


@lru_cache(maxsize=None)
def _lut(i0: float) -> tuple[np.ndarray, np.ndarray]:
    q_max = np.log(i0) + 0.5
    p_hi = 10.0
    s, _ = spectrum()
    while True:
        p = np.arange(0.0, p_hi + LUT_STEP / 2, LUT_STEP)
        q = -np.log(np.sum(s[:, None] * np.exp(-ratio("host")[:, None] * p[None, :]), axis=0))
        if q[-1] > q_max:
            break
        p_hi *= 2.0
    assert np.all(np.diff(q) > 0)
    return q, p


def project_poly(class_lines: dict, rng: np.random.Generator | None, i0: float) -> list:
    """class_lines: class -> (views, u, v) noise-free line integrals at E_ref. Returns linearized float32 views."""
    s, _ = spectrum()
    frac = np.zeros(np.shape(class_lines["host"]))
    r = {c: ratio(c) for c in CLASSES}
    for j in range(len(s)):
        frac += s[j] * np.exp(-sum(r[c][j] * class_lines[c] for c in CLASSES))
    if rng is not None:
        q = -np.log(np.maximum(rng.poisson(i0 * frac), 1) / i0)
    else:
        q = -np.log(frac)
    qt, pt = _lut(float(i0))
    lin = np.interp(q, qt, pt)
    return [lin[i].astype(np.float32) for i in range(lin.shape[0])]


def config() -> dict:
    s, e_ref = spectrum()
    return {"kvp": KVP, "filter_al_mm": FILTER_AL_MM, "e_ref_kev": e_ref, "materials": MATERIAL,
            "mu_ref_per_mm": {el: mu_ref(el) for el in ("Al", "Fe")}, "spectrum": s.tolist()}
