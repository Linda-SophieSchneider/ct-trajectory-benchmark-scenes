"""Benchmark your own planner against two baselines on one occlusion family.

    python examples/quickstart.py            # needs diffct-mlx for the simulation part
"""

import numpy as np

import ctscenes
from ctscenes import sim
from ctscenes.baselines import RADIUS, plan_all, prior_scene
from ctscenes.evaluate import Scorer

K = 40          # views
SEED = 190012


def my_planner(known_scene: dict, k: int) -> np.ndarray:
    """Your method goes here. It sees host and block, never the defects. Here: random views in a 35 degree band."""
    rng = np.random.default_rng(0)
    phi = rng.uniform(0, 2 * np.pi, k)
    e = np.deg2rad(rng.uniform(-35, 35, k))
    return RADIUS * np.column_stack([np.cos(e) * np.cos(phi), np.cos(e) * np.sin(phi), np.sin(e)])


levels = ctscenes.generate("occlusion", SEED)
print("levels:", [p["factor"] for p in levels])

for L, problem in enumerate(levels):
    views, _ = plan_all(problem, K, emax=35.0)
    candidates = {"mine": my_planner(prior_scene(problem), K), "circle": views["circle"], "saddle": views["saddle"]}
    score = Scorer(problem)
    vols = sim.volumes(problem, poly=False)
    row = []
    for name, src in candidates.items():
        rng = np.random.default_rng([SEED, L, K])          # same noise stream for every candidate
        rec = sim.reconstruct(sim.projections(vols, src, rng), src, iterations=20)
        row.append(f"{name} {score(rec)['C_plates']:.2f}")
    print(f"level {L} (transmission {problem['factor']}): " + "  ".join(row))
