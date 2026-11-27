"""Projection and reconstruction; skipped without diffct-mlx."""

import numpy as np
import pytest

pytest.importorskip("diffct_mlx")

import ctscenes  # noqa: E402
from ctscenes import sim as S  # noqa: E402
from ctscenes.evaluate import run_family  # noqa: E402


def test_line_integral_of_a_sphere():
    scene = {"shapes": [{"name": "host", "kind": "sphere", "center": [0, 0, 0], "radius": 10.0, "mu": 0.05}],
             "features": []}
    vol = S.volume_zyx(scene, S.PROJ_SHAPE_XYZ, S.PROJ_VOXEL)
    li = S.line_integrals(vol, np.array([[500.0, 0, 0]]))[0]
    assert li.max() == pytest.approx(2 * 10.0 * 0.05, rel=0.02)


def test_pipeline_runs():
    lv = ctscenes.generate("F1", 190012)
    res = run_family(lv[3:], budgets=[12], methods=["circle", "saddle"], iterations=3, log=None)
    sc = res["levels"]["0"]["budgets"]["12"]
    assert all(np.isfinite(v["scores"]["C_plates"]) for v in sc.values())
