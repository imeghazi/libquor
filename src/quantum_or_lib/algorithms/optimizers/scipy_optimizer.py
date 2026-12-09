"""
quantum_or_lib/algorithms/optimizers/scipy_optimizer.py

Optimizer backed by scipy.optimize.minimize (COBYLA, Nelder-Mead, ...).
"""

from ._base import BaseOptimizer, PlateauDetector
from quantum_or_lib.utils.optional import require


class _EarlyStop(Exception):
    """Internal signal used to break out of scipy's minimize loop early."""


class ScipyOptimizer(BaseOptimizer):
    """
    Gradient-free (or scipy-internal-gradient) optimizer backed by
    scipy.optimize.minimize. Suitable for methods such as COBYLA,
    Nelder-Mead, or Powell.

    Requires the 'scipy' extra: pip install quantum_or_lib[scipy]
    """

    def __init__(self, method: str = "COBYLA", relative_tol: bool = False, **scipy_options):
        """
        Args:
            method:        name of the scipy.optimize.minimize method.
            relative_tol:  opt-in. Early stopping with the PlateauDetector of
                           the loop-based optimizers (FVQE's): relative
                           spread for plateau="energy", plateau="best"
                           supported. Default False: absolute max - min < tol
                           on the cost, plateau="energy" only.
            scipy_options: extra keyword arguments forwarded to the
                           method's `options` dict.

        Raises:
            ImportError: if scipy is not installed.
        """
        self._minimize = require(
            "scipy.optimize", "scipy", feature="ScipyOptimizer"
        ).minimize
        self.method = method
        self.relative_tol = relative_tol
        self.scipy_options = scipy_options

    def optimize(
        self,
        evaluator,
        theta0,
        max_eval,
        callback=None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        plateau: str = "energy",
    ):
        """
        Minimizes EvalResult.cost using scipy.optimize.minimize.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array.
            max_eval:       hard budget on the total number of calls to
                             `evaluator`.
            callback:       optional callable(theta, result) invoked on
                             every objective evaluation.
            tol:            plateau-detection threshold on `result.cost`.
                            If set, optimization stops early once the cost
                            has varied by less than `tol` (max - min) over
                            the last `patience` objective evaluations.
                            None (default) disables early stopping.
            patience:       size of the sliding window, in evaluations,
                            used for plateau detection. Ignored if `tol`
                            is None.
            min_iterations: minimum number of objective evaluations before
                            early stopping is allowed to trigger. Ignored
                            if `tol` is None.

        Returns:
            Optimized parameter array.
        """
        detector = (
            PlateauDetector(tol, patience, min_iterations, plateau)
            if self.relative_tol
            else None
        )
        if plateau != "energy" and detector is None:
            raise NotImplementedError(
                f"ScipyOptimizer supports only plateau='energy', got {plateau!r}."
            )
        cost_window = []
        last_theta = {"x": theta0.copy()}

        def objective(theta):
            """Evaluate theta for scipy, report it, and raise _EarlyStop once the cost plateaus."""
            result = evaluator(theta)
            last_theta["x"] = theta
            if callback:
                callback(theta, result)

            if tol is not None:
                cost_window.append(result.cost)
                if len(cost_window) > patience:
                    cost_window.pop(0)
                if (
                    len(cost_window) == patience
                    and len(cost_window) + 0 >= min_iterations
                    and max(cost_window) - min(cost_window) < tol
                ):
                    raise _EarlyStop()

            return result.cost

        fev_key = "maxfev" if self.method in ("Nelder-Mead", "Powell") else "maxiter"

        try:
            res = self._minimize(
                objective,
                theta0,
                method=self.method,
                options={fev_key: max_eval, **self.scipy_options},
            )
            return res.x
        except _EarlyStop:
            return last_theta["x"]

    def config_repr(self) -> str:
        """Returns a string encoding the scipy method name."""
        rel = ", relative_tol=True" if self.relative_tol else ""
        return f"ScipyOptimizer(method={self.method}{rel})"
