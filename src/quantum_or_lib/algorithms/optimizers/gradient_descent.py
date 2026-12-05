"""
quantum_or_lib/algorithms/optimizers/gradient_descent.py

Plain gradient descent with an injectable gradient estimator.
"""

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

    def optimize(
        self,
        evaluator,
        theta0,
        num_iterations,
        callback=None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
    ):
        """
        Runs fixed-learning-rate gradient descent on EvalResult.cost.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array.
            num_iterations: max number of gradient steps.
            callback:       optional callable(theta, result) invoked once
                             per step, before the update.
            tol:            plateau-detection threshold on `result.cost`.
                            If set, stops early once the cost has varied
                            by less than `tol` (max - min) over the last
                            `patience` steps. None (default) disables
                            early stopping.
            patience:       size of the sliding window, in steps, used for
                            plateau detection. Ignored if `tol` is None.
            min_iterations: minimum number of steps before early stopping
                            is allowed to trigger. Ignored if `tol` is
                            None.

        Returns:
            Optimized parameter array.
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
                if i + 1 >= min_iterations and len(cost_window) == patience:
                    spread = max(cost_window) - min(cost_window)
                    scale = max(abs(c) for c in cost_window)
                    relative_spread = spread / (scale + 1e-12)
                    if relative_spread < tol:
                        break

            grad = self.gradient_estimator.estimate(evaluator, theta, key="cost")
            theta = theta - self.lr * grad
        return theta

    def config_repr(self) -> str:
        """Returns a string encoding the learning rate and gradient estimator config."""
        return f"GradientDescent(lr={self.lr}, grad={self.gradient_estimator.config_repr()})"
