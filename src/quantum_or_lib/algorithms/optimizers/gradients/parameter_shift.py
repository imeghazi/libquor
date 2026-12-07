"""
quantum_or_lib/algorithms/optimizers/gradients/parameter_shift.py

Parameter-shift-rule gradient estimator.
"""

import math

import numpy as np

from ._base import BaseGradientEstimator


def _value(result, key: str) -> float:
    """Extracts the scalar to differentiate from an EvalResult."""
    return result.cost if key == "cost" else result.extra[key]


class ParameterShift(BaseGradientEstimator):
    """
    Parameter shift rule gradient estimator for parametrized quantum circuits
    with generators of eigenvalues ±1/2 (e.g. Pauli rotations).

    Exact (not an approximation) for gates satisfying this condition, at the
    cost of two extra circuit evaluations per parameter.
    """

    def estimate(self, evaluator, theta: np.ndarray, key: str = "cost") -> np.ndarray:
        """
        Estimates the gradient via the shift rule: for each parameter,
        evaluates the objective at theta_i ± pi/2 and takes half the
        difference, d/dtheta_i f = (f(theta_i + pi/2) - f(theta_i - pi/2)) / 2
        (exact for generators with eigenvalues ±1/2, e.g. RY(theta)).

        Args:
            evaluator: callable(thetas) -> list[EvalResult] on a list of
                       points, like VariationalAlgorithm.evaluate: the 2n
                       shifted points (+0, -0, +1, -1, ...) are passed in
                       one call, which FVQE executes in one
                       runner.execute_compiled.
            theta:     point at which to estimate the gradient.
            key:       "cost" or an EvalResult.extra key to differentiate.

        Returns:
            Gradient array, same shape as theta.
        """
        points = []
        for i in range(len(theta)):
            t_plus, t_minus = theta.copy(), theta.copy()
            t_plus[i] += math.pi / 2
            t_minus[i] -= math.pi / 2
            points += [t_plus, t_minus]
        results = evaluator(points)
        grad = np.zeros_like(theta)
        for i in range(len(theta)):
            grad[i] = 0.5 * (_value(results[2 * i], key) - _value(results[2 * i + 1], key))
        return grad
