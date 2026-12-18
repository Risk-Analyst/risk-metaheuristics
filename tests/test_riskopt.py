import numpy as np
import pytest

from riskopt import ALGORITHMS, RiskResponseProblem


@pytest.fixture(scope="module")
def problem():
    return RiskResponseProblem.synthetic(n_risks=25, seed=7)


def brute_force(p):
    import itertools

    best = (None, float("inf"))
    for combo in itertools.product(*[range(k) for k in p.n_options]):
        c = np.array(combo)
        v = p.objective(c)
        if v < best[1]:
            best = (c, v)
    return best


def test_exact_matches_brute_force():
    p = RiskResponseProblem.synthetic(n_risks=7, seed=3)
    choice, value = p.solve_exact()
    _, bf_value = brute_force(p)
    assert p.is_feasible(choice)
    assert value == pytest.approx(bf_value)
    assert p.objective(choice) == pytest.approx(value)


def test_infeasible_always_worse_than_feasible(problem):
    cheapest = np.array([int(np.argmin(c)) for c in problem.costs])
    priciest = np.array([int(np.argmax(c)) for c in problem.costs])
    assert problem.is_feasible(cheapest)
    assert not problem.is_feasible(priciest)
    assert problem.objective(priciest) > problem.objective(cheapest)


def test_decode_in_range(problem):
    x = np.array([0.0] * problem.n_risks), np.array([1.0] * problem.n_risks)
    for v in x:
        idx = problem.decode(v)
        assert (idx >= 0).all() and (idx < problem.n_options).all()


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_algorithm_near_optimal(problem, name):
    _, optimum = problem.solve_exact()
    res = ALGORITHMS[name](problem, n_iter=150, seed=1)
    assert problem.is_feasible(res.best_choice)
    assert res.best_objective == pytest.approx(problem.objective(res.best_choice))
    assert res.best_objective <= optimum * 1.10, f"{name} gap too large"
    # convergence curve is monotonically non-increasing
    assert all(a >= b for a, b in zip(res.history, res.history[1:]))


@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_reproducible_with_seed(problem, name):
    a = ALGORITHMS[name](problem, n_iter=20, seed=42)
    b = ALGORITHMS[name](problem, n_iter=20, seed=42)
    assert a.best_objective == b.best_objective


def test_load_sample_csv():
    from pathlib import Path

    p = RiskResponseProblem.from_csv(Path(__file__).parents[1] / "data" / "sample_risk_register.csv", budget=120)
    assert p.n_risks == 15
    choice, value = p.solve_exact()
    assert p.cost_of(choice) <= 120
