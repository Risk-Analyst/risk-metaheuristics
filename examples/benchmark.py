"""Benchmark GA, ACO, GWO and PSO against the exact (DP) optimum.

Usage:
    python examples/benchmark.py            # sample register + synthetic 60-risk register
Outputs (in results/):
    convergence.png, boxplot.png, summary.md, best_plan.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from riskopt import ALGORITHMS, RiskResponseProblem  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(10)
N_ITER = 200
COLORS = {"GA": "#2a78d6", "ACO": "#e8743b", "GWO": "#3a9e5c", "PSO": "#9b59b6"}

scenarios = {
    "Sample register (15 risks, budget 120 k$)": RiskResponseProblem.from_csv(
        ROOT / "data" / "sample_risk_register.csv", budget=120
    ),
    "Synthetic register (60 risks)": RiskResponseProblem.synthetic(n_risks=60, seed=2026),
}

fig_c, axes_c = plt.subplots(1, len(scenarios), figsize=(13, 4.5))
fig_b, axes_b = plt.subplots(1, len(scenarios), figsize=(13, 4.5))
lines = ["| Scenario | Algorithm | Best gap | Mean gap | Std | Hit optimum | Time / run |", "|---|---|---|---|---|---|---|"]

for (title, prob), ax_c, ax_b in zip(scenarios.items(), axes_c, axes_b):
    opt_choice, opt = prob.solve_exact()
    gaps = {}
    for name, algo in ALGORITHMS.items():
        t0 = time.perf_counter()
        runs = [algo(prob, n_iter=N_ITER, seed=s) for s in SEEDS]
        elapsed = (time.perf_counter() - t0) / len(runs)
        g = np.array([100 * (r.best_objective - opt) / opt for r in runs])
        gaps[name] = g
        hist = np.array([r.history for r in runs])
        med = np.median(hist, axis=0)
        ax_c.plot(100 * (med - opt) / opt, label=name, color=COLORS[name], lw=2)
        lines.append(
            f"| {title.split(' (')[0]} | {name} | {g.min():.2f}% | {g.mean():.2f}% | {g.std():.2f}% | "
            f"{int((g < 1e-6).sum())}/{len(g)} | {elapsed:.2f}s |"
        )
    ax_c.set(title=title, xlabel="Iteration", ylabel="Gap to optimum (%) — median of 10 runs", yscale="symlog")
    ax_c.grid(alpha=0.3)
    ax_c.legend()
    ax_b.boxplot(list(gaps.values()), tick_labels=list(gaps), patch_artist=True,
                 boxprops=dict(facecolor="#dbe8f7"))
    ax_b.set(title=title, ylabel="Final gap to optimum (%)")
    ax_b.grid(alpha=0.3, axis="y")

    if title.startswith("Sample"):
        with open(OUT / "best_plan.csv", "w", newline="", encoding="utf-8") as f:
            rows = prob.describe(opt_choice)
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        base = prob.exposure_of(np.zeros(prob.n_risks, dtype=int))
        lines_plan = (
            f"\n**Sample register:** accepting all risks gives exposure {base:.1f}; the optimal plan "
            f"spends {prob.cost_of(opt_choice):.0f}/{prob.budget:.0f} k$ and reduces exposure to {opt:.1f} "
            f"(**-{100 * (1 - opt / base):.1f}%**).\n"
        )

fig_c.tight_layout()
fig_c.savefig(OUT / "convergence.png", dpi=150)
fig_b.tight_layout()
fig_b.savefig(OUT / "boxplot.png", dpi=150)
summary = "\n".join(lines) + "\n" + lines_plan
(OUT / "summary.md").write_text(summary, encoding="utf-8")
print(summary)
