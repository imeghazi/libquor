import numpy as np
from ._base import BaseOptimizer


class ScipyOptimizer(BaseOptimizer):
    """
    Gradient-free (or scipy-internal-gradient) optimizer backed by
    scipy.optimize.minimize. Suitable for methods such as COBYLA,
    Nelder-Mead, or Powell.

    Requires the 'scipy' extra: pip install quantum_or_lib[scipy]
    """

    def __init__(self, method: str = "COBYLA", **scipy_options):
        """
        Args:
            method:        name of the scipy.optimize.minimize method.
            scipy_options: extra keyword arguments forwarded to the
                           method's `options` dict.

        Raises:
            ImportError: if scipy is not installed.
        """
        try:
            from scipy.optimize import minimize
        except ImportError as e:
            raise ImportError(
                "ScipyOptimizer requires scipy. Install it with: "
                "pip install quantum_or_lib[scipy]"
            ) from e
        self._minimize = minimize
        self.method = method
        self.scipy_options = scipy_options

    def optimize(self, evaluator, theta0, max_eval, callback=None):
        """
        Minimizes EvalResult.cost using scipy.optimize.minimize.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array.
            max_eval:       hard budget on the total number of calls to
                             `evaluator`.
            callback:       optional callable(theta, result) invoked on
                             every objective evaluation.

        Returns:
            Optimized parameter array.
        """

        def objective(theta):
            result = evaluator(theta)
            if callback:
                callback(theta, result)
            return result.cost

        fev_key = "maxfev" if self.method in ("Nelder-Mead", "Powell") else "maxiter"

        res = self._minimize(
            objective,
            theta0,
            method=self.method,
            options={fev_key: max_eval, **self.scipy_options},
        )
        return res.x

    def config_repr(self) -> str:
        """Returns a string encoding the scipy method name."""
        return f"ScipyOptimizer(method={self.method})"
