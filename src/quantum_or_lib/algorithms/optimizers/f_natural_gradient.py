import math
import numpy as np
from ._base import BaseOptimizer


class FilteredNaturalGradient(BaseOptimizer):
    """
    Natural gradient optimizer for FVQE, following Amaro et al. (2022).
    Uses the filtered cost value (EvalResult.extra["filtered_F"]) to derive
    both the learning rate and the gradient direction, rather than the
    average cost directly.

    Requires evaluator(theta).extra to contain the key "filtered_F".
    """

    def __init__(self, gradient_estimator):
        """
        Args:
            gradient_estimator: object exposing estimate(evaluator, theta,
                                key) -> np.ndarray, used to differentiate
                                the filtered value.
        """
        self.gradient_estimator = gradient_estimator

    def optimize(
        self,
        evaluator,
        theta0,
        num_iterations,
        callback=None,
        tol: float = None,
        patience: int = 10,
        min_iterations: int = 0,
    ):
        """
        Runs the FVQE natural gradient update loop.

        Args:
            evaluator:      callable(theta) -> EvalResult, with
                            extra["filtered_F"] populated.
            theta0:         initial parameter array.
            num_iterations: max number of update steps.
            callback:       optional callable(theta, result) invoked once
                             per step, before the update.
            tol:            plateau-detection threshold on `result.cost`.
                            If set, the loop stops early once the cost has
                            varied by less than `tol` (max - min) over the
                            last `patience` steps. None (default) disables
                            early stopping.
            patience:       size of the sliding window, in steps, used for
                            plateau detection. Ignored if `tol` is None.
            min_iterations: minimum number of steps to run before early
                            stopping is allowed to trigger. Ignored if `tol`
                            is None.

        Returns:
            Tuple of (optimized parameter array, updated counts_history).
        """
        theta = theta0.copy()
        cost_window = []
        for i in range(num_iterations):
            result = evaluator(theta)
            if callback:
                callback(theta, result)

            if tol is not None:
                cost_window.append(result.cost)
                if len(cost_window) > patience:
                    cost_window.pop(0)
                if (
                    i + 1 >= min_iterations
                    and len(cost_window) == patience
                    and max(cost_window) - min(cost_window) < tol
                ):
                    break
            if tol is not None:
                cost_window.append(result.cost)
                if len(cost_window) > patience:
                    cost_window.pop(0)
                if i + 1 >= min_iterations and len(cost_window) == patience:
                    spread = max(cost_window) - min(cost_window)
                    scale = max(abs(c) for c in cost_window)
                    relative_spread = spread / (scale + 1e-12)
                    if relative_spread < tol:
                        break
            filtered_F = result.extra["filtered_F"]
            denom = 4 * math.sqrt(filtered_F**2)

            lr = denom / filtered_F
            grad = (
                -self.gradient_estimator.estimate(evaluator, theta, key="filtered_F")
                / denom
            )
            theta = theta - lr * grad

        return theta

    def config_repr(self) -> str:
        """Returns a string encoding the gradient estimator config."""
        return f"NaturalGradientFVQE(grad={self.gradient_estimator.config_repr()})"
