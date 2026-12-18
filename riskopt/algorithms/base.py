"""Shared result container and helpers for all optimisers."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    algorithm: str
    best_choice: np.ndarray
    best_objective: float
    history: list[float] = field(default_factory=list)  # best-so-far objective per iteration

    def __repr__(self) -> str:
        return f"Result({self.algorithm}, best_objective={self.best_objective:.4f}, iterations={len(self.history)})"


class BestTracker:
    """Keeps the global best solution and the convergence curve."""

    def __init__(self, problem):
        self.problem = problem
        self.choice: np.ndarray | None = None
        self.value = float("inf")
        self.history: list[float] = []

    def offer(self, choice: np.ndarray, value: float | None = None) -> float:
        if value is None:
            value = self.problem.objective(choice)
        if value < self.value:
            self.value = value
            self.choice = np.array(choice, dtype=int)
        return value

    def end_iteration(self) -> None:
        self.history.append(self.value)

    def result(self, name: str) -> Result:
        return Result(name, self.choice, self.value, self.history)
