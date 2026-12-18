# 🐜🐺🧬 risk-metaheuristics

**Nature-inspired optimisation of risk-response portfolios.** It uses Genetic Algorithm, Ant Colony, Grey Wolf and Particle Swarm, benchmarked against the exact optimum.

[![tests](https://github.com/CyberSecurityDeveloper/risk-metaheuristics/actions/workflows/tests.yml/badge.svg)](https://github.com/CyberSecurityDeveloper/risk-metaheuristics/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Topic](https://img.shields.io/badge/AI%20for%20Risk-metaheuristics-orange)

---

## 🎯 The risk-management problem

A risk register contains *n* risks. For each risk the risk owner can choose one of several **responses** (ISO 31000 / PMBOK):
*Accept · Mitigate · Transfer · Avoid*. Each response has a **cost** and leaves a **residual exposure**
(residual probability × residual impact). With a limited risk-treatment budget *B*:

$$
\min_{x} \sum_{i=1}^{n} \sum_{j \in R_i} E_{ij}\,x_{ij}
\quad \text{s.t.} \quad
\sum_{i}\sum_{j} C_{ij}\,x_{ij} \le B,\qquad
\sum_{j \in R_i} x_{ij} = 1 \;\; \forall i,\qquad x_{ij}\in\{0,1\}
$$

This is a **Multiple-Choice Knapsack Problem** (NP-hard). For real registers with hundreds of risks and
interacting constraints, exact methods stop scaling, and that's where metaheuristics come in.

## 🧠 Algorithms

| Algorithm | Encoding | Key idea |
|---|---|---|
| **Genetic Algorithm (GA)** | integer genes | tournament selection, uniform crossover, random-reset mutation, elitism |
| **Ant Colony Optimization (ACO)** | constructive | Max-Min Ant System; heuristic = *exposure reduction per unit cost*; budget-aware construction |
| **Grey Wolf Optimizer (GWO)** | continuous → random-key | wolves follow α, β, δ leaders; *a* decays 2 → 0 |
| **Particle Swarm Optimization (PSO)** | continuous → random-key | inertia 0.9 → 0.4, velocity clamping |
| **Exact DP baseline** | — | dynamic programming over integer budget, used as ground truth to measure the optimality gap |

Constraint handling: a static penalty that guarantees **every feasible plan ranks better than any infeasible plan**.

## 🚀 Quick start

```bash
git clone https://github.com/CyberSecurityDeveloper/risk-metaheuristics.git
cd risk-metaheuristics
pip install -r requirements.txt
```

```python
from riskopt import RiskResponseProblem, ant_colony, grey_wolf

problem = RiskResponseProblem.from_csv("data/sample_risk_register.csv", budget=120)  # k$

result = ant_colony(problem, n_iter=200, seed=1)
print(result.best_objective)                 # total residual exposure
for row in problem.describe(result.best_choice):
    print(row["risk_id"], row["risk"], "->", row["response"])

optimal_plan, optimum = problem.solve_exact()  # ground truth
```

Run the benchmark (10 seeds × 4 algorithms × 2 scenarios) to generate convergence plots and a results table in `results/`:

```bash
python examples/benchmark.py
```

## 📂 Data format

`data/sample_risk_register.csv` is a 15-risk register spanning supply chain, cyber, compliance, financial and **AI governance** risks
(model bias, model drift). Long format, one row per response option:

| risk_id | risk_name | category | option | cost | residual_probability | residual_impact |
|---|---|---|---|---|---|---|
| R02 | Ransomware attack on ERP | Cyber | Mitigate - EDR and backups | 22 | 0.08 | 60 |

Use your own register in the same format.

## 🗺️ Roadmap

- [ ] Multi-objective version (cost vs. exposure Pareto front, NSGA-II / MOGWO)
- [ ] Risk interdependencies (link to [risk-network-sna](https://github.com/CyberSecurityDeveloper/risk-network-sna))
- [ ] Whale Optimization Algorithm and Harris Hawks
- [ ] Streamlit UI

## 📚 References

- Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey Wolf Optimizer. *Advances in Engineering Software*, 69, 46–61.
- Dorigo, M., & Stützle, T. (2004). *Ant Colony Optimization*. MIT Press.
- Stützle, T., & Hoos, H. H. (2000). MAX–MIN Ant System. *Future Generation Computer Systems*, 16(8), 889–914.
- Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proc. IEEE ICNN*.
- ISO 31000:2018. *Risk management: Guidelines*.

## 📖 Citation

If you use this toolkit, please cite it (see `CITATION.cff`).

---
**Author:** Mohammad Sadegh Khatibpour · [ORCID](https://orcid.org/0009-0007-4285-3035) · [LinkedIn](https://www.linkedin.com/in/chief-risk-officer/)
