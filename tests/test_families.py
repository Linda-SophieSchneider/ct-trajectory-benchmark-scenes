"""Families, baselines and physics. Needs the four host meshes of the seeds below (downloaded on first use)."""

import copy

import numpy as np
import pytest

import ctscenes
from ctscenes import baselines as B
from ctscenes import families as G
from ctscenes import poly as P

F1_SEED, F2_SEED, F3_SEED, F4_SEED = 190012, 190117, 190048, 190020


def _local(problem, pts):
    h = problem["scene"]["shapes"][0]
    return (np.atleast_2d(pts) - np.asarray(h["center"])) @ np.asarray(h["rotation_matrix"])


def test_f1_only_block_changes():
    sc = ctscenes.generate("occlusion", F1_SEED)
    assert sc is not None
    assert len(sc[0]["scene"]["shapes"]) + 1 == len(sc[1]["scene"]["shapes"])
    for s in sc[1:]:
        assert s["scene"]["features"] == sc[0]["scene"]["features"]
        assert s["scene"]["shapes"][:-1] == sc[0]["scene"]["shapes"]
    t = [s["block"]["thickness_mm"] for s in sc[1:]]
    assert np.all(np.diff(t) > 0)
    for s in sc[1:]:
        assert P.spectral_transmission(s["block"]["thickness_mm"]) == pytest.approx(s["factor"], abs=1e-6)
        box = s["scene"]["shapes"][-1]
        assert np.exp(-box["mu"] * s["block"]["thickness_mm"]) == pytest.approx(s["factor"], abs=1e-9)
        assert P.class_scenes(s["scene"])["blocker"]["shapes"][-1]["mu"] == box["mu_ref"]


def test_f2_length_and_roi_plates():
    sc = ctscenes.generate("F2", F2_SEED)
    assert sc is not None
    for s in sc:
        assert s["length_mm"] == pytest.approx(s["factor"] * G.FOV_MM, abs=1e-3)
        assert s["plates_in_roi"] >= 2
    np.testing.assert_allclose([s["build_direction"] for s in sc], [sc[0]["build_direction"]] * 4)


def test_f3_defects_fixed_in_part_frame():
    sc = ctscenes.generate("remount_tilt", F3_SEED)
    assert sc is not None
    ref = np.vstack([_local(sc[0], f["center"]) for f in sc[0]["scene"]["features"]])
    for s in sc[1:]:
        got = np.vstack([_local(s, f["center"]) for f in s["scene"]["features"]])
        np.testing.assert_allclose(got, ref, atol=1e-9)
    tilts = [np.degrees(np.arccos(G.build_direction(s)[2])) for s in sc]
    assert np.all(np.diff(tilts) > 5)


def test_f4_layers_fixed_contour_angle():
    sc = ctscenes.generate("contour_angle", F4_SEED)
    assert sc is not None
    layers = lambda s: [f for f in s["scene"]["features"] if f.get("origin") != "contour"]  # noqa: E731
    for s in sc:
        assert layers(s) == layers(sc[0])
        assert abs(s["contour_angle_deg"] - s["factor"]) <= G.CONFLICT_TOL_DEG


def test_deterministic_and_splits():
    assert ctscenes.generate("F1", F1_SEED) == ctscenes.generate("F1", F1_SEED)
    assert ctscenes.generate("F1", F1_SEED, split="held_out") is None   # this host is in the train split
    assert ctscenes.generate("F1", F1_SEED, split="all") == ctscenes.generate("F1", F1_SEED)


def test_baselines_do_not_read_defects():
    """Moving or deleting defects and inclusions changes no baseline except the defect-aware reference."""
    prob = ctscenes.generate("F1", F1_SEED)[2]
    other = copy.deepcopy(prob)
    other["scene"]["features"] = other["scene"]["features"][:1]
    for f in other["scene"]["features"]:
        f["center"] = (np.asarray(f["center"]) + 0.7).tolist()
    other["scene"]["shapes"] = [s for s in other["scene"]["shapes"] if not s["name"].startswith("clutter_")]
    assert B.prior_scene(prob) == B.prior_scene(other)
    a, _ = B.plan_all(prob, 12, G.E_MAX)
    b, _ = B.plan_all(other, 12, G.E_MAX)
    for m in B.RANKED:
        np.testing.assert_array_equal(a[m], b[m], err_msg=m)
        assert a[m].shape == (12, 3)


def test_spectrum_and_linearization():
    s, e_ref = P.spectrum()
    assert s.sum() == pytest.approx(1.0) and 30 < e_ref < 60
    t = [P.spectral_transmission(x) for x in (0.0, 1.0, 5.0, 10.0)]
    assert t[0] == pytest.approx(1.0) and np.all(np.diff(t) < 0)
    lines = {c: np.zeros((1, 4, 4)) for c in P.CLASSES}
    lines["host"][:] = 2.0
    out = P.project_poly(lines, None, 1e5)[0]
    np.testing.assert_allclose(out, 2.0, atol=2e-3)   # host-only data are linearized exactly


def test_voxelize_and_scorer():
    from ctscenes.evaluate import Scorer

    p = ctscenes.generate("F1", F1_SEED)[0]
    vol = ctscenes.voxelize(p)
    assert vol.shape == (208, 208, 208) and vol.max() > 0
    sc = Scorer(p)
    r = sc(sc.reference)                     # the ground truth scores close to 1
    assert r["C_plates"] > 0.6 and r["nrmse_host"] < 1e-6


def test_features_finite():
    from ctscenes.features import features

    f = features(ctscenes.generate("F1", F1_SEED)[3])
    assert all(np.isfinite(v) for v in f.values())
    assert f["share_rays_T_below_0.05"] > 0
