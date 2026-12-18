"""Grey Wolf Optimizer (GWO), Mirjalili et al. (2014).

Wolves move in the continuous space [0, 1)^n guided by the three best wolves
(alpha, beta, delta). Positions are decoded to discrete responses with
random-key decoding (see RiskResponseProblem.decode).
"""
from __future__ import annotations

import numpy as np

from .base import BestTracker, Result


def grey_wolf(problem, n_agents: int = 30, n_iter: int = 200, seed: int | None = None) -> Result:
    rng = np.random.default_rng(seed)
    n = problem.n_risks
    X = rng.random((n_agents, n))
    tracker = BestTracker(problem)
    fit = np.array([tracker.offer(problem.decode(x)) for x in X])

    for t in range(n_iter):
        leaders = X[np.argsort(fit)[:3]].copy()
        a = 2.0 * (1 - t / n_iter)  # decreases linearly 2 -> 0: exploration -> exploitation
        new = np.zeros_like(X)
        for leader in leaders:
            A = 2 * a * rng.random((n_agents, n)) - a
            C = 2 * rng.random((n_agents, n))
            D = np.abs(C * leader - X)
            new += leader - A * D
        X = np.clip(new / 3.0, 0.0, 1.0 - 1e-12)
        fit = np.array([tracker.offer(problem.decode(x)) for x in X])
        tracker.end_iteration()

    return tracker.result("Grey Wolf Optimizer")
