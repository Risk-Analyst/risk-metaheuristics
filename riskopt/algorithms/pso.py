"""Particle Swarm Optimization (PSO) with linearly decreasing inertia.

Particles fly in [0, 1)^n and are decoded to discrete responses with
random-key decoding (see RiskResponseProblem.decode).
"""
from __future__ import annotations

import numpy as np

from .base import BestTracker, Result


def particle_swarm(
    problem,
    n_agents: int = 30,
    n_iter: int = 200,
    w_start: float = 0.9,
    w_end: float = 0.4,
    c1: float = 1.5,
    c2: float = 1.5,
    v_max: float = 0.2,
    seed: int | None = None,
) -> Result:
    rng = np.random.default_rng(seed)
    n = problem.n_risks
    X = rng.random((n_agents, n))
    V = rng.uniform(-v_max, v_max, (n_agents, n))
    tracker = BestTracker(problem)

    pbest = X.copy()
    pbest_val = np.array([tracker.offer(problem.decode(x)) for x in X])
    gbest = pbest[np.argmin(pbest_val)].copy()

    for t in range(n_iter):
        w = w_start - (w_start - w_end) * t / n_iter
        r1, r2 = rng.random((n_agents, n)), rng.random((n_agents, n))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -v_max, v_max)
        X = np.clip(X + V, 0.0, 1.0 - 1e-12)

        vals = np.array([tracker.offer(problem.decode(x)) for x in X])
        improved = vals < pbest_val
        pbest[improved], pbest_val[improved] = X[improved], vals[improved]
        gbest = pbest[np.argmin(pbest_val)].copy()
        tracker.end_iteration()

    return tracker.result("Particle Swarm Optimization")
