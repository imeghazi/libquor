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
        self, evaluator, theta0, num_iterations, counts_history, callback=None
    ):
        """
        Runs the FVQE natural gradient update loop.

        Args:
            evaluator:      callable(theta) -> EvalResult, with
                            extra["filtered_F"] populated.
            theta0:         initial parameter array.
            num_iterations: number of update steps.
            callback:       optional callable(theta, result) invoked once
                             per step, before the update.

        Returns:
            Optimized parameter array.
        """
        theta = theta0.copy()
        for _ in range(num_iterations):
            result = evaluator(theta)
            if callback:
                callback(theta, result)

            filtered_F = result.extra["filtered_F"]
            denom = 4 * math.sqrt(filtered_F**2)
            if denom == 0:
                continue

            lr = denom / filtered_F
            grad = (
                -self.gradient_estimator.estimate(evaluator, theta, key="filtered_F")
                / denom
            )
            theta = theta - lr * grad

            counts_history.append(result.counts)
        return theta, counts_history

    def config_repr(self) -> str:
        """Returns a string encoding the gradient estimator config."""
        return f"NaturalGradientFVQE(grad={self.gradient_estimator.config_repr()})"
