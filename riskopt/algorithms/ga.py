"""Genetic Algorithm (GA) for risk-response selection.

Integer encoding: gene i = index of the response chosen for risk i.
Operators: tournament selection, uniform crossover, random-reset mutation, elitism.
"""
from __future__ import annotations

import numpy as np

from .base import BestTracker, Result


def genetic_algorithm(
    problem,
    n_agents: int = 40,
    n_iter: int = 200,
    crossover_rate: float = 0.9,
    mutation_rate: float | None = None,
    tournament_size: int = 3,
    elite: int = 2,
    seed: int | None = None,
) -> Result:
    rng = np.random.default_rng(seed)
    n, k = problem.n_risks, problem.n_options
    mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / n

    pop = rng.integers(0, k, size=(n_agents, n))
    tracker = BestTracker(problem)
    fit = np.array([tracker.offer(ind) for ind in pop])

    def tournament() -> np.ndarray:
        idx = rng.choice(n_agents, tournament_size, replace=False)
        return pop[idx[np.argmin(fit[idx])]]

    for _ in range(n_iter):
        order = np.argsort(fit)
        children = [pop[i].copy() for i in order[:elite]]
        while len(children) < n_agents:
            a, b = tournament(), tournament()
            if rng.random() < crossover_rate:
                mask = rng.random(n) < 0.5
                child = np.where(mask, a, b)
            else:
                child = a.copy()
            mutate = rng.random(n) < mutation_rate
            child[mutate] = rng.integers(0, k[mutate])
            children.append(child)
        pop = np.array(children)
        fit = np.array([tracker.offer(ind) for ind in pop])
        tracker.end_iteration()

    return tracker.result("Genetic Algorithm")
