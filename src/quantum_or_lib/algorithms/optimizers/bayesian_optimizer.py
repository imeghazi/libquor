import numpy as np
from ._base import BaseOptimizer


class BayesianOptimizer(BaseOptimizer):
    """
    Gaussian-process-based Bayesian optimizer backed by the
    bayesian-optimization package. Well suited to expensive, noisy
    objectives with a small number of parameters.

    Requires the 'bayesian' extra: pip install quantum_or_lib[bayesian]
    """

    def __init__(self, bounds: tuple = (-np.pi, np.pi), init_points: int = 5, **bo_kwargs):
        """
        Args:
            bounds:      (low, high) search bounds applied to every
                         parameter.
            init_points: number of random exploration points before the
                         Gaussian process model kicks in.
            bo_kwargs:   extra keyword arguments forwarded to
                         BayesianOptimization.

        Raises:
            ImportError: if bayesian-optimization is not installed.
        """
        try:
            from bayes_opt import BayesianOptimization
        except ImportError as e:
            raise ImportError(
                "BayesianOptimizer requires bayesian-optimization. Install it with: "
                "pip install quantum_or_lib[bayesian]"
            ) from e
        self._BayesianOptimization = BayesianOptimization
        self.bounds = bounds
        self.init_points = init_points
        self.bo_kwargs = bo_kwargs

    def optimize(self, evaluator, theta0, num_iterations, callback=None):
        """
        Minimizes EvalResult.cost using Gaussian process optimization.
        Internally negates the objective since bayes_opt maximizes.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array (length determines the
                             number of named dimensions).
            num_iterations: number of optimization iterations (n_iter).
            callback:       optional callable(theta, result) invoked on
                             every objective evaluation.

        Returns:
            Optimized parameter array.
        """
        n = len(theta0)
        names = [f"p{i}" for i in range(n)]
        pbounds = {name: self.bounds for name in names}

        def objective(**kwargs):
            theta = np.array([kwargs[name] for name in names])
            result = evaluator(theta)
            if callback:
                callback(theta, result)
            return -result.cost  # bayes_opt maximizes

        optimizer = self._BayesianOptimization(
            f=objective, pbounds=pbounds, verbose=0, **self.bo_kwargs
        )
        optimizer.probe(params={name: float(v) for name, v in zip(names, theta0)}, lazy=True)
        optimizer.maximize(init_points=self.init_points, n_iter=num_iterations)

        best = optimizer.max["params"]
        return np.array([best[name] for name in names])

    def config_repr(self) -> str:
        """Returns a string encoding the search bounds."""
        return f"BayesianOptimizer(bounds={self.bounds})"