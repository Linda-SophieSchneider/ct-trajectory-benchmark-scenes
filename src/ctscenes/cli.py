"""Command line: ``ctscenes generate | fetch-meshes | voxelize | features | preview | run``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import ctscenes
from .families import FAMILIES, NAMES, SPLITS, _key


def _levels(a) -> list[dict]:
    lv = ctscenes.generate(a.family, a.seed, a.split)
    if lv is None:
        sys.exit(f"seed {a.seed} gives no complete {a.family} family; try `ctscenes generate {a.family} --n 1 "
                 f"--start {a.seed}`")
    return lv


def cmd_generate(a):
    a.out.mkdir(parents=True, exist_ok=True)
    fam = _key(a.family)
    seeds = [a.seed] if a.seed is not None else ctscenes.find_seeds(fam, a.n, a.start, a.split)
    for s in seeds:
        lv = ctscenes.generate(fam, s, a.split)
        if lv is None:
            print(f"seed {s}: no complete {fam} family", file=sys.stderr)
            continue
        for L, p in enumerate(lv):
            ctscenes.save(p, a.out / f"{fam}_seed_{s:06d}_L{L}.json")
        print(f"{fam} seed {s}: levels {[p['factor'] for p in lv]} -> {a.out}")


def cmd_fetch(a):
    from .meshes import fetch_all

    print(f"fetched {fetch_all()} meshes")


def cmd_voxelize(a):
    p = ctscenes.load(a.scene)
    np.save(a.out, ctscenes.voxelize(p, fine=a.fine))
    print(a.out)


def cmd_features(a):
    from .features import features

    print(json.dumps(features(ctscenes.load(a.scene), a.emax), indent=1))


def cmd_preview(a):
    from .preview import family_figure

    family_figure(_levels(a), a.out)
    print(a.out)


def cmd_run(a):
    from .evaluate import run_family

    res = run_family(_levels(a), a.budgets, a.methods, a.poly, a.iterations, a.emax)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res))
    for L, lv in res["levels"].items():
        for k, e in lv["budgets"].items():
            row = "  ".join(f"{m} {v['scores']['C_plates']:.2f}" for m, v in e.items())
            print(f"level {L} ({lv['factor']}), {k} views: {row}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ctscenes", description=ctscenes.__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fams = list(FAMILIES) + list(NAMES.values())

    def fam_args(p, seed_required=True):
        p.add_argument("family", choices=fams)
        p.add_argument("--seed", type=int, required=seed_required)
        p.add_argument("--split", choices=SPLITS, default="train")

    p = sub.add_parser("generate", help="write the four level scenes of a family as JSON")
    fam_args(p, seed_required=False)
    p.add_argument("--n", type=int, default=1, help="number of seeds when --seed is not given")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("scenes"))
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("fetch-meshes", help="download all 474 host meshes (about 170 MB) into the cache")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("voxelize", help="ground-truth volume of a scene JSON as .npy (z, y, x), 1/mm")
    p.add_argument("scene", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fine", action="store_true", help="projection grid (0.14 mm) instead of 0.28 mm")
    p.set_defaults(fn=cmd_voxelize)

    p = sub.add_parser("features", help="prior-computable features of a scene JSON")
    p.add_argument("scene", type=Path)
    p.add_argument("--emax", type=float, default=35.0)
    p.set_defaults(fn=cmd_features)

    p = sub.add_parser("preview", help="PNG of the four levels (needs matplotlib)")
    fam_args(p)
    p.add_argument("--out", type=Path, default=Path("preview.png"))
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("run", help="plan, simulate, reconstruct and score every baseline (needs diffct-mlx)")
    fam_args(p)
    p.add_argument("--budgets", type=int, nargs="+", default=[40, 80])
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--poly", action="store_true", help="polychromatic data with beam hardening")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--emax", type=float, default=35.0)
    p.add_argument("--out", type=Path, default=Path("results.json"))
    p.set_defaults(fn=cmd_run)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
