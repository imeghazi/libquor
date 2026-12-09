"""
quantum_or_lib/algorithms/optimizers/fixed_parameters.py

Control optimizer: the loop of a gradient optimizer without the update.
"""

from ._base import BaseOptimizer, PlateauDetector


class FixedParameters(BaseOptimizer):
    """
    Keeps theta at theta0 while doing every evaluation a gradient optimizer
    does: each iteration evaluates theta (recorded by the callback) and
    estimates the gradient with `gradient_estimator` (the parameter-shift
    points are sampled), then discards it.

    Compared with the same algorithm learning theta (GradientDescent,
    FilteredNaturalGradient), it samples the same circuits as often, so the
    samples, cost evaluations and time per iteration are the same: what
    differs is only whether theta learns. It measures how much of the
    result comes from sampling alone.
    """

    def __init__(self, gradient_estimator, key: str = "cost"):
        """
        Args:
            gradient_estimator: object exposing estimate(evaluator, theta,
                                key) -> np.ndarray, e.g. ParameterShift.
            key:                value differentiated (and discarded): "cost"
                                or an EvalResult.extra key ("filtered_F" for
                                FVQE), as the learning optimizer would.
        """
        self.gradient_estimator = gradient_estimator
        self.key = key

    def optimize(
        self,
        evaluator,
        theta0,
        num_iterations,
        callback=None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        plateau: str = "energy",
    ):
        """
        Runs the loop of GradientDescent with theta never updated.

        Args:
            evaluator, theta0, num_iterations, callback, tol, patience,
            min_iterations, plateau: as GradientDescent.optimize.

        Returns:
            theta0 (a copy).
        """
        theta = theta0.copy()
        detector = PlateauDetector(tol, patience, min_iterations, plateau)
        for _ in range(num_iterations):
            result = evaluator(theta)
            if callback:
                callback(theta, result)
            if detector.update(result):
                break
            self.gradient_estimator.estimate(evaluator, theta, key=self.key)
        return theta

    def config_repr(self) -> str:
        """Returns a string encoding the gradient estimator and key."""
        return f"FixedParameters(grad={self.gradient_estimator.config_repr()}, key={self.key})"
