"""Trajectory optimizers of increasing power over one shared planning objective.

All of them return ``k`` source positions on the sphere of radius ``model.radius`` with
``|elevation| <= model.elevation_max_deg``. The ladder, weakest first:

``circle`` (no optimization) < ``random_search`` < ``family_search`` < ``greedy`` <
``greedy_swap`` <= ``milp`` (exact over the pool) < ``cma_refine`` (continuous refinement
of a pool solution, which can leave the pool).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .planning import PlanningModel, sources_from_angles


@dataclass
class Result:
    name: str
    sources: np.ndarray
    planning_value: float
    evaluations: int
    info: dict = field(default_factory=dict)


def circle(model: PlanningModel, k: int) -> Result:
    phi = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    sources = sources_from_angles(phi, np.zeros(k), model.radius)
    return Result("circle", sources, model.value_sources(sources), 1)


def random_search(model: PlanningModel, k: int, budget: int, rng: np.random.Generator) -> Result:
    n = len(model.pool)
    best_value, best_idx, values = -1.0, None, []
    for _ in range(budget):
        idx = rng.choice(n, size=k, replace=False)
        value = model.value_indices(idx)
        values.append(value)
        if value > best_value:
            best_value, best_idx = value, idx
    return Result("random", model.pool[best_idx], best_value, budget,
                  {"mean_random_value": float(np.mean(values))})


def family_configs(k: int, elevation_max_deg: float) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Parametric orbits as (label, phi, elevation) arrays, all within the elevation limit."""
    emax = np.deg2rad(elevation_max_deg)
    phi = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    configs: list[tuple[str, np.ndarray, np.ndarray]] = []
    levels = np.linspace(-emax, emax, 33)
    for e0 in levels:
        configs.append((f"circle_e{np.rad2deg(e0):+.1f}", phi, np.full(k, e0)))
    spans = np.linspace(emax / 16.0, emax, 16)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for span in spans:
        sin_e = np.sin(span) * (-1.0 + 2.0 * (np.arange(k) + 0.5) / k)
        configs.append((f"band_{np.rad2deg(span):.1f}", golden * np.arange(k), np.arcsin(sin_e)))
        for turns in (1, 2, 3):
            configs.append((f"helix_{np.rad2deg(span):.1f}_t{turns}",
                            np.linspace(0.0, 2.0 * np.pi * turns, k, endpoint=False),
                            np.linspace(-span, span, k)))
    for amp in np.linspace(emax / 8.0, emax, 8):
        for lobes in (1, 2, 3):
            for phase in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
                configs.append((f"saddle_{np.rad2deg(amp):.1f}_l{lobes}_p{phase:.2f}", phi,
                                amp * np.sin(lobes * phi + phase)))
    pair_levels = np.linspace(-emax, emax, 17)
    half = k // 2
    for i, e1 in enumerate(pair_levels):
        for e2 in pair_levels[i + 1:]:
            elev = np.concatenate([np.full(half, e1), np.full(k - half, e2)])
            ph = np.concatenate([np.linspace(0, 2 * np.pi, half, endpoint=False),
                                 np.linspace(0, 2 * np.pi, k - half, endpoint=False) + np.pi / max(1, k - half)])
            configs.append((f"two_circle_{np.rad2deg(e1):+.1f}_{np.rad2deg(e2):+.1f}", ph, elev))
    return configs


def family_search(model: PlanningModel, k: int) -> Result:
    best = None
    configs = family_configs(k, model.elevation_max_deg)
    for label, phi, elevation in configs:
        sources = sources_from_angles(phi, elevation, model.radius)
        value = model.value_sources(sources)
        if best is None or value > best[0]:
            best = (value, label, sources)
    return Result("family", best[2], best[0], len(configs), {"best_family": best[1]})


def _greedy_indices(model: PlanningModel, k: int) -> list[int]:
    Q = model.Q
    counts = np.zeros(Q.shape[0])
    chosen: list[int] = []
    for _ in range(k):
        gains = model.value_matrix(counts[:, None] + Q)
        gains[chosen] = -np.inf
        best = int(np.argmax(gains))
        chosen.append(best)
        counts = counts + Q[:, best]
    return chosen


def greedy(model: PlanningModel, k: int) -> Result:
    idx = _greedy_indices(model, k)
    return Result("greedy", model.pool[idx], model.value_indices(idx), k * len(model.pool),
                  {"indices": idx})


def swap_improve(model: PlanningModel, indices: list[int], max_passes: int = 200) -> tuple[list[int], int]:
    """Best-improvement 1-swap local search on the pool."""
    Q = model.Q
    chosen = list(indices)
    counts = Q[:, chosen].sum(axis=1)
    passes = 0
    for passes in range(1, max_passes + 1):
        base = model.value_counts(counts)
        best_gain, best_move = 1e-12, None
        mask = np.zeros(Q.shape[1], dtype=bool)
        mask[chosen] = True
        for position, current in enumerate(chosen):
            values = model.value_matrix((counts - Q[:, current])[:, None] + Q)
            values[mask] = -np.inf
            cand = int(np.argmax(values))
            if values[cand] - base > best_gain:
                best_gain, best_move = values[cand] - base, (position, cand)
        if best_move is None:
            break
        position, cand = best_move
        counts = counts - Q[:, chosen[position]] + Q[:, cand]
        chosen[position] = cand
    return chosen, passes


def greedy_swap(model: PlanningModel, k: int) -> Result:
    idx, passes = swap_improve(model, _greedy_indices(model, k))
    return Result("greedy_swap", model.pool[idx], model.value_indices(idx),
                  k * len(model.pool) * (passes + 1), {"indices": idx, "swap_passes": passes})


def _tangent_points(tau: float, c_max: float, n: int = 16) -> np.ndarray:
    """Tangent abscissae for the concave saturation, dense near 0 where curvature is high."""
    return np.concatenate([[0.0], np.geomspace(0.05 * tau, max(c_max, 0.1 * tau), n - 1)])


def milp(model: PlanningModel, k: int, time_limit: float = 120.0, highs_seed: int | None = None,
         n_tangents: int = 16, extra_points: np.ndarray | None = None) -> Result:
    """Certified pool optimum of the model's objective (HiGHS via scipy).

    The concave saturation ``h(c) = 1 - exp(-c/tau)`` is replaced by the minimum of its
    tangents, an outer approximation. That makes the MILP's dual bound a valid UPPER bound
    on the true pool optimum, and the incumbent's exact value a lower bound:

        maximize  sum_u w_u t_u
        s.t.      t_u <= h(c_j) + h'(c_j) (sum_p Q_up x_p - c_j)   for every tangent j,
                  t_u <= 1,   sum_p x_p = k,   x binary.

    For the worst-member objective there is a single ``t`` shared by every defect member
    (maximize ``t``), with the same tangent cuts per member.

    ``highs_seed`` sets HiGHS' ``random_seed`` (passed through scipy verbatim); it is used
    only to retry a solve that ended in a solver error.

    ``extra_points`` (shape ``(m, U_all)``, counts per unit) adds ``m`` further tangents per
    unit at those counts; any extra tangent keeps the bound valid and can only tighten it.
    """
    import warnings
    from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp
    from scipy.sparse import csr_matrix, hstack, vstack, identity, kron

    worst = model.objective == "worst_member"
    Q, w, tau = model.Q, model.weights, model.tau
    if worst:
        Q, tau = Q[: model.units.n_defect], tau[: model.units.n_defect]
    U, P = Q.shape
    T = 1 if worst else U  # number of epigraph variables
    link = csr_matrix(np.ones((U, 1))) if worst else identity(U, format="csr")
    c_max = np.sort(Q, axis=1)[:, -k:].sum(axis=1)  # largest attainable count per unit
    blocks, rhs = [], []
    Qs = csr_matrix(Q)
    points = [np.array([_tangent_points(tau[u], c_max[u], n_tangents)[j] for u in range(U)])
              for j in range(n_tangents)]
    if extra_points is not None:
        points += [np.asarray(row, dtype=float)[:U] for row in np.atleast_2d(extra_points)]
    for cj in points:
        slope = np.exp(-cj / tau) / tau
        value = 1.0 - np.exp(-cj / tau)
        # t_u - slope_u * (Q x)_u <= value_u - slope_u * c_j
        blocks.append(hstack([-csr_matrix(Qs.multiply(slope[:, None])), link]))
        rhs.append(value - slope * cj)
    A = vstack(blocks + [hstack([csr_matrix(np.ones((1, P))), csr_matrix((1, T))])]).tocsr()
    lower = np.concatenate([np.full(U * len(points), -np.inf), [k]])
    upper = np.concatenate([np.concatenate(rhs), [k]])
    c = np.concatenate([np.zeros(P), [-1.0] if worst else -w])
    integrality = np.concatenate([np.ones(P), np.zeros(T)])
    bounds = Bounds(np.zeros(P + T), np.ones(P + T))
    options = {"time_limit": time_limit, "disp": False}
    if highs_seed is not None:
        options["random_seed"] = int(highs_seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options", category=RuntimeWarning)
        res = scipy_milp(c, constraints=LinearConstraint(A, lower, upper), integrality=integrality,
                         bounds=bounds, options=options)
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    idx = [int(i) for i in np.argsort(-res.x[:P])[:k]]
    value = model.value_indices(idx)
    dual = getattr(res, "mip_dual_bound", None)
    upper_bound = float(-dual) if dual is not None and np.isfinite(dual) else float(-res.fun)
    return Result("milp", model.pool[idx], value, 0,
                  {"indices": idx, "status": int(res.status), "message": str(res.message), "highs_seed": highs_seed,
                   "upper_bound": upper_bound, "outer_objective": float(-res.fun),
                   "certified_gap": float((upper_bound - value) / max(upper_bound, 1e-12))})


def milp_certificate(model: PlanningModel, k: int, rounds: int = 4, time_per_round: float = 150.0,
                     n_tangents: int = 32, tol: float = 2e-4) -> Result:
    """Tightened certificate: Kelley cutting planes on the tangent outer approximation.

    Each round solves the MILP, then adds one tangent per unit at the incumbent's counts, so
    the next outer model is exact at every incumbent so far. Every round's dual bound is a
    valid upper bound, so the reported bound is their minimum; the incumbent is the best
    exact value seen. Stops early once the certified gap is below ``tol``.
    """
    extra: list[np.ndarray] = []
    best, upper, history = None, np.inf, []
    for r in range(rounds):
        res = milp(model, k, time_per_round, n_tangents=n_tangents,
                   extra_points=np.array(extra) if extra else None)
        upper = min(upper, res.info["upper_bound"])
        if best is None or res.planning_value > best.planning_value:
            best = res
        gap = (upper - best.planning_value) / max(upper, 1e-12)
        history.append({"round": r, "upper_bound": res.info["upper_bound"], "incumbent": res.planning_value,
                        "status": res.info["status"], "gap": gap})
        if gap < tol:
            break
        extra.append(model.Q[:, res.info["indices"]].sum(axis=1))
    info = {**best.info, "upper_bound": float(upper),
            "certified_gap": float((upper - best.planning_value) / max(upper, 1e-12)),
            "rounds": history, "n_tangents": n_tangents, "time_per_round": time_per_round}
    return Result("milp", best.sources, best.planning_value, 0, info)


def milp_with_retry(model: PlanningModel, k: int, time_limit: float = 120.0) -> Result:
    """The MILP, retried once with HiGHS ``random_seed = 1`` after a solver error.
    A second failure propagates."""
    try:
        result = milp(model, k, time_limit)
        result.info["retried"] = False
    except RuntimeError as first:
        result = milp(model, k, time_limit, highs_seed=1)
        result.info["retried"] = True
        result.info["first_error"] = str(first)
    return result


def _cmaes(f, x0: np.ndarray, sigma: float, budget: int, rng: np.random.Generator):
    """Minimal (mu/mu_w, lambda)-CMA-ES, maximizing ``f``; elitist in what it returns."""
    n = len(x0)
    lam = 4 + int(3 * np.log(n))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights**2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean = np.array(x0, dtype=float)
    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    D = np.ones(n)
    C = np.eye(n)
    best_value, best_x = f(mean), mean.copy()
    evals, generation = 1, 0
    while evals + lam <= budget:
        generation += 1
        z = rng.standard_normal((lam, n))
        y = z @ (B * D).T
        X = mean + sigma * y
        fitness = np.array([f(x) for x in X])
        evals += lam
        order = np.argsort(-fitness)
        if fitness[order[0]] > best_value:
            best_value, best_x = float(fitness[order[0]]), X[order[0]].copy()
        y_sel = y[order[:mu]]
        yw = weights @ y_sel
        mean = mean + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / D))
        hsig = float(np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * generation)) / chi_n < 1.4 + 2 / (n + 1))
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (y_sel.T * weights) @ y_sel)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1))
        C = np.triu(C) + np.triu(C, 1).T
        eigvals, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(eigvals, 1e-20))
    return best_value, best_x, evals


def cma_refine(model: PlanningModel, init_sources: np.ndarray, budget: int,
               rng: np.random.Generator, sigma0: float = 0.03, name: str = "milp_cma") -> Result:
    """Continuous refinement of a view set; parameters are (phi_i, u_i) with
    ``sin(e_i) = sin(e_max) * tanh(u_i)`` so the elevation limit always holds."""
    k = len(init_sources)
    smax = float(np.sin(np.deg2rad(model.elevation_max_deg)))
    dirs = init_sources / np.linalg.norm(init_sources, axis=1, keepdims=True)
    phi0 = np.arctan2(dirs[:, 1], dirs[:, 0])
    u0 = np.arctanh(np.clip(dirs[:, 2] / smax, -0.999, 0.999))
    x0 = np.concatenate([phi0, u0])

    def decode(x: np.ndarray) -> np.ndarray:
        return sources_from_angles(x[:k], np.arcsin(smax * np.tanh(x[k:])), model.radius)

    value, x, evals = _cmaes(lambda x: model.value_sources(decode(x)), x0, sigma0, budget, rng)
    return Result(name, decode(x), value, evals)


def simulated_annealing(model: PlanningModel, k: int, budget: int, rng: np.random.Generator,
                        t_start: float = 0.02, t_end: float = 1e-4) -> Result:
    """Swap-move simulated annealing on the pool, one objective evaluation per move.

    Starts from a random subset; geometric cooling from ``t_start`` to ``t_end`` (in units
    of F, which lies in [0, 1]). Returns the best subset visited. Counts are updated
    incrementally, so a move costs O(units), not O(units * k).
    """
    Q = model.Q
    n = Q.shape[1]
    chosen = [int(i) for i in rng.choice(n, size=k, replace=False)]
    in_set = np.zeros(n, dtype=bool)
    in_set[chosen] = True
    counts = Q[:, chosen].sum(axis=1)
    value = model.value_counts(counts)
    best_value, best = value, list(chosen)
    for step in range(1, budget):
        temperature = t_start * (t_end / t_start) ** (step / max(1, budget - 1))
        position = int(rng.integers(k))
        candidate = int(rng.integers(n))
        while in_set[candidate]:
            candidate = int(rng.integers(n))
        trial_counts = counts - Q[:, chosen[position]] + Q[:, candidate]
        trial_value = model.value_counts(trial_counts)
        if trial_value >= value or rng.uniform() < np.exp((trial_value - value) / temperature):
            in_set[chosen[position]] = False
            in_set[candidate] = True
            chosen[position] = candidate
            counts, value = trial_counts, trial_value
            if value > best_value:
                best_value, best = value, list(chosen)
    model.evaluations += budget
    return Result("annealing", model.pool[best], best_value, budget, {"indices": best})


def genetic_algorithm(model: PlanningModel, k: int, budget: int, rng: np.random.Generator,
                      population: int = 40, mutation_prob: float = 0.5) -> Result:
    """Steady-state genetic algorithm on k-subsets of the pool.

    Population of ``population`` random subsets; binary tournament selection; subset
    crossover (the child is k elements drawn uniformly from the union of the parents);
    mutation = one random swap with probability ``mutation_prob``; the child replaces the
    current worst member. ``budget`` objective evaluations in total, the initial population
    included. Returns the best subset ever evaluated.
    """
    Q = model.Q
    n = Q.shape[1]
    pop = [rng.choice(n, size=k, replace=False) for _ in range(population)]
    values = np.array([model.value_counts(Q[:, p].sum(axis=1)) for p in pop])
    evals = population
    best_value, best = float(values.max()), pop[int(values.argmax())].copy()

    def tournament() -> int:
        a, b = rng.integers(population, size=2)
        return int(a) if values[a] >= values[b] else int(b)

    while evals < budget:
        union = np.union1d(pop[tournament()], pop[tournament()])
        child = rng.choice(union, size=k, replace=False)
        if rng.uniform() < mutation_prob:
            candidate = int(rng.integers(n))
            while candidate in child:
                candidate = int(rng.integers(n))
            child[int(rng.integers(k))] = candidate
        value = model.value_counts(Q[:, child].sum(axis=1))
        evals += 1
        worst = int(values.argmin())
        pop[worst], values[worst] = child, value
        if value > best_value:
            best_value, best = value, child.copy()
    model.evaluations += evals
    idx = [int(i) for i in best]
    return Result("ga", model.pool[idx], best_value, evals, {"indices": idx})


def cma_from_random(model: PlanningModel, k: int, budget: int, rng: np.random.Generator,
                    sigma0: float = 0.3) -> Result:
    """Continuous CMA-ES over (azimuth, elevation) of k views, started from a random pool subset."""
    start = model.pool[rng.choice(len(model.pool), size=k, replace=False)]
    return cma_refine(model, start, budget, rng, sigma0=sigma0, name="cma")
