"""
quantum_or_lib/algorithms/optimizers/gradients/finite_difference.py

Central finite-difference gradient estimator.
"""

import numpy as np
from ._base import BaseGradientEstimator
from .parameter_shift import _value


class FiniteDifference(BaseGradientEstimator):
    """
    Central finite difference gradient estimator. Approximate, but works for
    any objective regardless of the underlying gate generators — useful when
    the parameter shift rule's eigenvalue assumption does not hold.
    """

    def __init__(self, eps: float = 1e-3):
        """
        Args:
            eps: finite step size used for the central difference.
        """
        self.eps = eps

    def estimate(self, evaluator, theta: np.ndarray, key: str = "cost") -> np.ndarray:
        """
        Estimates the gradient via central finite differences.

        Args:
            evaluator: callable(theta) -> EvalResult.
            theta:     point at which to estimate the gradient.
            key:       "cost" or an EvalResult.extra key to differentiate.

        Returns:
            Gradient array, same shape as theta.
        """
        grad = np.zeros_like(theta)
        for i in range(len(theta)):
            t_plus, t_minus = theta.copy(), theta.copy()
            t_plus[i] += self.eps
            t_minus[i] -= self.eps
            grad[i] = (_value(evaluator(t_plus), key) - _value(evaluator(t_minus), key)) / (2 * self.eps)
        return grad

    def config_repr(self) -> str:
        """Returns a string encoding the step size."""
        return f"FiniteDifference(eps={self.eps})"