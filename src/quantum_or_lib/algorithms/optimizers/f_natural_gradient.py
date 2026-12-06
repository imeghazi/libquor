"""
quantum_or_lib/algorithms/optimizers/f_natural_gradient.py

Filtered natural-gradient optimizer used by FVQE (Amaro et al., 2022).
"""

from ._base import BaseOptimizer, PlateauDetector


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
        plateau: str = "energy",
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
            plateau:        "energy" (default) or "best", see PlateauDetector.

        Returns:
            Tuple of (optimized parameter array, updated counts_history).
        """
        theta = theta0.copy()
        detector = PlateauDetector(tol, patience, min_iterations, plateau)
        for _ in range(num_iterations):
            result = evaluator(theta)
            if callback:
                callback(theta, result)
            if detector.update(result):
                break

            # Amaro et al. (2022), with <F> = filtered_F = mean of c^(-tau):
            #   Eq. (6)  dC/dtheta_j   = -(d<F>/dtheta_j) / (2 sqrt(<F^2>))
            #   App. B   d2C/dtheta_j2 =  <F> / (4 sqrt(<F^2>))
            #   Eq. (7)  theta <- theta - eta * dC/dtheta, eta = inverse Hessian
            #            diagonal (Table 1: "inv. Hess. d.")
            # sqrt(<F^2>) cancels: theta <- theta + 2 (d<F>/dtheta) / <F>.
            filtered_F = result.extra["filtered_F"]
            grad_F = self.gradient_estimator.estimate(
                evaluator, theta, key="filtered_F"
            )
            theta = theta + 2.0 * grad_F / filtered_F

        return theta

    def config_repr(self) -> str:
        """Returns a string encoding the gradient estimator config."""
        return f"NaturalGradientFVQE(grad={self.gradient_estimator.config_repr()})"
