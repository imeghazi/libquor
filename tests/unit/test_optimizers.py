import numpy as np
import pytest

from quantum_or_lib.algorithms._result import EvalResult
from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
from quantum_or_lib.algorithms.optimizers.gradients.finite_difference import FiniteDifference
from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift


class Counter:
    """f(theta) = sum(1 - cos(theta_i - target_i)): a 'circuit-like' landscape, min 0."""

    def __init__(self, target):
        self.target = np.asarray(target, dtype=float)
        self.calls = 0

    def __call__(self, theta):
        self.calls += 1
        return EvalResult(
            cost=float(np.sum(1 - np.cos(np.asarray(theta) - self.target))),
            extra={"aux": float(np.sum(np.sin(theta)))},
        )

    def grad(self, theta):
        return np.sin(np.asarray(theta) - self.target)


THETA = np.array([0.3, -1.1, 2.0])


def test_finite_difference_gradient():
    f = Counter([0.5, 0.0, -0.4])
    g = FiniteDifference(eps=1e-4).estimate(f, THETA.copy())
    assert np.allclose(g, f.grad(THETA), atol=1e-6)


def test_finite_difference_on_extra_key():
    f = Counter([0.0, 0.0, 0.0])
    g = FiniteDifference(eps=1e-5).estimate(f, THETA.copy(), key="aux")
    assert np.allclose(g, np.cos(THETA), atol=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="BUG ParameterShift: returns f(t+pi/2) - f(t-pi/2) without the 1/2 "
    "factor, i.e. twice the gradient of rotation-gate circuits",
)
def test_parameter_shift_is_exact_for_rotation_landscape():
    f = Counter([0.5, 0.0, -0.4])
    g = ParameterShift().estimate(f, THETA.copy())
    assert np.allclose(g, f.grad(THETA), atol=1e-12)


def test_parameter_shift_direction():
    f = Counter([0.5, 0.0, -0.4])
    g = ParameterShift().estimate(f, THETA.copy())
    assert np.allclose(g / np.linalg.norm(g), f.grad(THETA) / np.linalg.norm(f.grad(THETA)))


def test_gradient_descent_converges_and_respects_budget():
    f = Counter([0.5, 0.0, -0.4])
    opt = GradientDescent(FiniteDifference(eps=1e-4), lr=0.5)
    budget = 60
    theta = opt.optimize(f, THETA.copy(), budget)
    assert f(theta).cost < 1e-3
    assert theta.shape == THETA.shape


def test_gradient_descent_callback_and_early_stop():
    f = Counter([0.5, 0.0, -0.4])
    seen = []
    opt = GradientDescent(FiniteDifference(eps=1e-4), lr=0.5)
    opt.optimize(f, THETA.copy(), 500, callback=lambda t, r: seen.append(r.cost), tol=1e-9, patience=5)
    assert 0 < len(seen) < 500
    assert seen[-1] <= seen[0]


def test_scipy_optimizer():
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    f = Counter([0.5, 0.0, -0.4])
    seen = []
    theta = ScipyOptimizer(method="COBYLA").optimize(f, THETA.copy(), 200, callback=lambda t, r: seen.append(r))
    assert f(theta).cost < 1e-3
    assert len(seen) <= 200


def test_scipy_optimizer_early_stop():
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    f = Counter([0.5, 0.0, -0.4])
    seen = []
    ScipyOptimizer(method="COBYLA").optimize(
        f, THETA.copy(), 1000, callback=lambda t, r: seen.append(r), tol=1e-3, patience=5
    )
    assert len(seen) < 1000


def test_bayesian_optimizer_smoke():
    pytest.importorskip("bayes_opt")
    from quantum_or_lib.algorithms.optimizers.bayesian_optimizer import BayesianOptimizer

    f = Counter([0.5, 0.0])
    seen = []
    theta = BayesianOptimizer(init_points=3).optimize(
        f, np.array([1.0, 1.0]), 15, callback=lambda t, r: seen.append(r.cost)
    )
    assert theta.shape == (2,)
    assert min(seen) <= seen[0]


def test_config_repr_is_informative():
    assert "0.3" in GradientDescent(FiniteDifference(), lr=0.3).config_repr()
    assert "0.01" in FiniteDifference(eps=0.01).config_repr()


# --- PlateauDetector ------------------------------------------------------

from quantum_or_lib.algorithms.optimizers._base import PlateauDetector


def _r(cost, best):
    return EvalResult(cost=cost, best_cost=best, counts={}, extra={})


def _steps_until_stop(detector, results):
    for i, r in enumerate(results, start=1):
        if detector.update(r):
            return i
    return None


def test_plateau_disabled_without_tol():
    d = PlateauDetector(None, patience=2)
    assert _steps_until_stop(d, [_r(1, 1)] * 50) is None


def test_plateau_energy_ignores_stalled_best_while_energy_is_noisy():
    # Mean energy keeps oscillating by 20 %: never a plateau for "energy",
    # although the best cost has been stuck since the start.
    results = [_r(10 if i % 2 else 12, 5) for i in range(100)]
    assert _steps_until_stop(PlateauDetector(0.01, 5), results) is None
    assert _steps_until_stop(PlateauDetector(0.01, 5, metric="best"), results) == 6


def test_plateau_energy_matches_previous_rule():
    # Constant energy: stops as soon as the window (patience) is full.
    assert _steps_until_stop(PlateauDetector(0.01, 4), [_r(3, 3)] * 10) == 4
    # ... but never before min_iterations.
    assert _steps_until_stop(PlateauDetector(0.01, 4, 7), [_r(3, 3)] * 10) == 7


def test_plateau_best_waits_while_best_improves():
    # Best improves by 10 % every step for 10 steps, then stalls.
    bests = [100 * 0.9**i for i in range(10)] + [100 * 0.9**9] * 20
    results = [_r(200, b) for b in bests]
    # Stall starts after step 10; needs patience (3) steps without gain.
    assert _steps_until_stop(PlateauDetector(0.01, 3, metric="best"), results) == 13


def test_plateau_unknown_metric():
    with pytest.raises(ValueError):
        PlateauDetector(0.01, metric="median")


def test_gradient_descent_plateau_best():
    # cost is noisy-looking but best_cost is constant -> stops after patience+1.
    calls = {"n": 0}

    def evaluator(theta):
        calls["n"] += 1
        return EvalResult(cost=float(calls["n"] % 3), best_cost=1.0, counts={}, extra={})

    from quantum_or_lib.algorithms.optimizers.gradients.finite_difference import FiniteDifference as FD

    seen = []
    GradientDescent(FD(), lr=0.0).optimize(
        evaluator, np.zeros(1), 100, callback=lambda t, r: seen.append(r),
        tol=0.0, patience=4, plateau="best",
    )
    assert len(seen) == 5


def test_scipy_and_bayesian_reject_best_plateau():
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    with pytest.raises(NotImplementedError):
        ScipyOptimizer().optimize(lambda t: _r(1, 1), np.zeros(1), 5, tol=0.1, plateau="best")
