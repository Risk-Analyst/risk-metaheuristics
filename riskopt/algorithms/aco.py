"""Ant Colony Optimization (ACO, Max-Min Ant System variant).

Each ant walks the risk register in random order and picks one response per
risk with probability proportional to  tau^alpha * eta^beta, where
eta = (exposure reduction + eps) / (cost + 1)  is a "risk reduction per unit of
money" heuristic. Construction is budget-aware: only affordable responses are
considered while budget remains.
"""
from __future__ import annotations

import numpy as np

from .base import BestTracker, Result


def ant_colony(
    problem,
    n_agents: int = 30,
    n_iter: int = 200,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.1,
    seed: int | None = None,
) -> Result:
    rng = np.random.default_rng(seed)
    n = problem.n_risks
    eta = []
    for c, e in zip(problem.costs, problem.exposures):
        reduction = e.max() - e
        eta.append((reduction + 1e-3 * e.max() + 1e-9) / (c + 1.0))
    tau = [np.ones_like(h) for h in eta]
    tau_max, tau_min = 1.0, 0.01

    tracker = BestTracker(problem)

    def construct() -> np.ndarray:
        choice = np.zeros(n, dtype=int)
        remaining = problem.budget
        for i in rng.permutation(n):
            w = tau[i] ** alpha * eta[i] ** beta
            affordable = problem.costs[i] <= remaining + 1e-9
            if affordable.any():
                w = np.where(affordable, w, 0.0)
            p = w / w.sum()
            j = rng.choice(len(p), p=p)
            choice[i] = j
            remaining -= problem.costs[i][j]
        return choice

    for _ in range(n_iter):
        ants = [construct() for _ in range(n_agents)]
        vals = [tracker.offer(a) for a in ants]
        it_best = ants[int(np.argmin(vals))]

        # Evaporate, then deposit on iteration-best and global-best (MMAS style).
        deposit = 1.0 / (1.0 + tracker.value)
        for i in range(n):
            tau[i] *= 1.0 - rho
            tau[i][it_best[i]] += deposit
            tau[i][tracker.choice[i]] += deposit
            np.clip(tau[i], tau_min, tau_max, out=tau[i])
        tracker.end_iteration()

    return tracker.result("Ant Colony Optimization")
