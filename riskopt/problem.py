"""Risk-response selection problem.

Each risk in a register has several candidate responses (accept, mitigate,
transfer, avoid, ...). Every response has an implementation cost and leaves a
residual exposure (residual probability x residual impact). The goal is to
choose exactly one response per risk so that total residual exposure is
minimised without exceeding the risk-treatment budget.

This is a Multiple-Choice Knapsack Problem (MCKP), which is NP-hard, which is
why metaheuristics are a natural fit for large registers.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class RiskResponseProblem:
    risk_ids: list[str]
    risk_names: list[str]
    option_names: list[list[str]]
    costs: list[np.ndarray]
    exposures: list[np.ndarray]
    budget: float
    _max_total_exposure: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (len(self.risk_ids) == len(self.option_names) == len(self.costs) == len(self.exposures)):
            raise ValueError("All per-risk lists must have the same length.")
        self.costs = [np.asarray(c, dtype=float) for c in self.costs]
        self.exposures = [np.asarray(e, dtype=float) for e in self.exposures]
        self._max_total_exposure = float(sum(e.max() for e in self.exposures))

    # ------------------------------------------------------------------ info
    @property
    def n_risks(self) -> int:
        return len(self.risk_ids)

    @property
    def n_options(self) -> np.ndarray:
        return np.array([len(c) for c in self.costs])

    # ------------------------------------------------------------ evaluation
    def cost_of(self, choice: np.ndarray) -> float:
        return float(sum(self.costs[i][j] for i, j in enumerate(choice)))

    def exposure_of(self, choice: np.ndarray) -> float:
        return float(sum(self.exposures[i][j] for i, j in enumerate(choice)))

    def is_feasible(self, choice: np.ndarray) -> bool:
        return self.cost_of(choice) <= self.budget + 1e-9

    def objective(self, choice: np.ndarray) -> float:
        """Total residual exposure; infeasible solutions always rank worse
        than every feasible one (static penalty larger than any feasible value)."""
        cost = self.cost_of(choice)
        exposure = self.exposure_of(choice)
        overspend = cost - self.budget
        if overspend > 1e-9:
            return self._max_total_exposure + exposure + overspend
        return exposure

    def decode(self, x: np.ndarray) -> np.ndarray:
        """Map a continuous position in [0, 1)^n to option indices (random-key decoding)."""
        x = np.clip(x, 0.0, 1.0 - 1e-12)
        return np.floor(x * self.n_options).astype(int)

    def describe(self, choice: np.ndarray) -> list[dict]:
        return [
            {
                "risk_id": self.risk_ids[i],
                "risk": self.risk_names[i],
                "response": self.option_names[i][j],
                "cost": float(self.costs[i][j]),
                "residual_exposure": float(self.exposures[i][j]),
            }
            for i, j in enumerate(choice)
        ]

    # --------------------------------------------------------- exact solver
    def solve_exact(self) -> tuple[np.ndarray, float]:
        """Dynamic programming over integer budget units (costs must be integers).

        Used as a ground-truth baseline to measure metaheuristic quality.
        Complexity O(n_risks * budget * max_options).
        """
        if any(not np.allclose(c, np.round(c)) for c in self.costs):
            raise ValueError("solve_exact requires integer costs.")
        B = int(self.budget)
        INF = float("inf")
        dp = np.full(B + 1, INF)
        dp[0] = 0.0
        back = []
        for i in range(self.n_risks):
            new = np.full(B + 1, INF)
            arg = np.full(B + 1, -1, dtype=int)
            for j, (c, e) in enumerate(zip(self.costs[i].astype(int), self.exposures[i])):
                if c > B:
                    continue
                cand = np.full(B + 1, INF)
                cand[c:] = dp[: B + 1 - c] + e
                better = cand < new
                new[better] = cand[better]
                arg[better] = j
            dp = new
            back.append(arg)
        b = int(np.argmin(dp))
        if not np.isfinite(dp[b]):
            raise ValueError("No feasible solution within budget.")
        best = float(dp[b])
        choice = np.zeros(self.n_risks, dtype=int)
        for i in range(self.n_risks - 1, -1, -1):
            j = back[i][b]
            choice[i] = j
            b -= int(self.costs[i][j])
        return choice, best

    # ------------------------------------------------------------ factories
    @classmethod
    def from_csv(cls, path: str | Path, budget: float) -> "RiskResponseProblem":
        """Load a long-format risk register.

        Required columns: risk_id, risk_name, option, cost,
        residual_probability, residual_impact.
        """
        rows: dict[str, dict] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                d = rows.setdefault(r["risk_id"], {"name": r["risk_name"], "opts": [], "c": [], "e": []})
                d["opts"].append(r["option"])
                d["c"].append(float(r["cost"]))
                d["e"].append(float(r["residual_probability"]) * float(r["residual_impact"]))
        return cls(
            risk_ids=list(rows),
            risk_names=[d["name"] for d in rows.values()],
            option_names=[d["opts"] for d in rows.values()],
            costs=[d["c"] for d in rows.values()],
            exposures=[d["e"] for d in rows.values()],
            budget=budget,
        )

    @classmethod
    def synthetic(cls, n_risks: int = 30, budget_ratio: float = 0.35, seed: int = 0) -> "RiskResponseProblem":
        """Random but realistic register: costlier responses reduce more exposure."""
        rng = np.random.default_rng(seed)
        names = ["Accept", "Mitigate", "Transfer", "Avoid"]
        costs, exposures, opts = [], [], []
        for _ in range(n_risks):
            p, impact = rng.uniform(0.1, 0.9), rng.integers(10, 100)
            base = p * impact
            k = int(rng.integers(2, 5))
            reductions = np.sort(rng.uniform(0.2, 0.95, k - 1))
            c = np.concatenate([[0], np.sort(rng.integers(5, 60, k - 1))])
            e = np.concatenate([[base], base * (1 - reductions)])
            costs.append(c)
            exposures.append(np.round(e, 3))
            opts.append(names[:k])
        budget = float(int(budget_ratio * sum(c.max() for c in costs)))
        return cls(
            risk_ids=[f"R{i + 1:02d}" for i in range(n_risks)],
            risk_names=[f"Synthetic risk {i + 1}" for i in range(n_risks)],
            option_names=opts,
            costs=costs,
            exposures=exposures,
            budget=budget,
        )
