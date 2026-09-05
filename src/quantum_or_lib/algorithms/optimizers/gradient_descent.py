import numpy as np
from ._base import BaseOptimizer


class GradientDescent(BaseOptimizer):
    """
    Plain gradient descent optimizer. Delegates gradient estimation to an
    injected BaseGradientEstimator, decoupling the update rule from the
    gradient computation strategy.
    """

    def __init__(self, gradient_estimator, lr: float = 0.1):
        """
        Args:
            gradient_estimator: object exposing estimate(evaluator, theta,
                                key) -> np.ndarray (e.g. ParameterShift,
                                FiniteDifference, or a custom estimator).
            lr:                 learning rate.
        """
        self.gradient_estimator = gradient_estimator
        self.lr = lr

    def optimize(self, evaluator, theta0, num_iterations, callback=None):
        """
        Runs fixed-learning-rate gradient descent on EvalResult.cost.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array.
            num_iterations: number of gradient steps.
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
            grad = self.gradient_estimator.estimate(evaluator, theta, key="cost")
            theta = theta - self.lr * grad
        return theta

    def config_repr(self) -> str:
        """Returns a string encoding the learning rate and gradient estimator config."""
        return f"GradientDescent(lr={self.lr}, grad={self.gradient_estimator.config_repr()})"
