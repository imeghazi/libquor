"""
quantum_or_lib/algorithms/optimizers/bayesian_optimizer.py

Gaussian-process Bayesian optimizer (bayesian-optimization package).
"""

import numpy as np

from ._base import BaseOptimizer
from quantum_or_lib.utils.optional import require


class BayesianOptimizer(BaseOptimizer):
    """
    Gaussian-process-based Bayesian optimizer backed by the
    bayesian-optimization package. Well suited to expensive, noisy
    objectives with a small number of parameters.

    Requires the 'bayesian' extra: pip install quantum_or_lib[bayesian]
    """

    def __init__(
        self, bounds: tuple = (0, 2 * np.pi), init_points: int = 5, **bo_kwargs
    ):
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
        self._BayesianOptimization = require(
            "bayes_opt", "bayesian", feature="BayesianOptimizer"
        ).BayesianOptimization
        self.bounds = bounds
        self.init_points = init_points
        self.bo_kwargs = bo_kwargs

    @property
    def num_eval_overhead(self) -> int:
        """Evaluations spent outside the main loop: init_points random probes + the theta0 probe."""
        return self.init_points + 1  # +1 for the probed theta0 point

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
        Minimizes EvalResult.cost using Gaussian process optimization.
        Internally negates the objective since bayes_opt maximizes.

        Since bayes_opt has no native per-evaluation callback for
        early-stopping, plateau detection runs `maximize()` in successive
        blocks of `patience` iterations, checking the best cost seen after
        each block. This is coarser-grained than the per-step checks used
        by other optimizers (checks every `patience` calls rather than
        every call), but is the finest granularity bayes_opt allows.

        Args:
            evaluator:      callable(theta) -> EvalResult.
            theta0:         initial parameter array (length determines the
                             number of named dimensions).
            max_eval:       hard budget on the total number of calls to
                             `evaluator`.
            callback:       optional callable(theta, result) invoked on
                             every objective evaluation.
            tol:            plateau-detection threshold. If set, stops
                            early once the best cost found has varied by
                            less than `tol` between two successive blocks
                            of `patience` iterations. None (default)
                            disables early stopping.
            patience:       size of each optimization block, in iterations,
                            used for plateau detection. Ignored if `tol`
                            is None.
            min_iterations: minimum number of `maximize()` iterations
                            (beyond init_points) before early stopping is
                            allowed to trigger. Ignored if `tol` is None.

        Returns:
            Optimized parameter array.
        """
        if plateau != "energy":
            raise NotImplementedError(
                f"BayesianOptimizer supports only plateau='energy', got {plateau!r}."
            )
        n = len(theta0)
        names = [f"p{i}" for i in range(n)]
        pbounds = {name: self.bounds for name in names}

        reserved = self.init_points + 1  # probe point + random warm-up
        if max_eval < reserved:
            raise ValueError(
                f"max_eval={max_eval} is too small for init_points="
                f"{self.init_points} (needs at least {reserved} evaluations)."
            )
        n_iter_total = max_eval - reserved

        def objective(**kwargs):
            """Map bayes-opt keyword params to theta, evaluate, and return -cost (bayes-opt maximises)."""
            theta = np.array([kwargs[name] for name in names])
            result = evaluator(theta)
            if callback:
                callback(theta, result)
            return -result.cost

        optimizer = self._BayesianOptimization(
            f=objective, pbounds=pbounds, verbose=0, **self.bo_kwargs
        )
        optimizer.probe(
            params={name: float(v) for name, v in zip(names, theta0)}, lazy=True
        )

        if tol is None:
            optimizer.maximize(init_points=self.init_points, n_iter=n_iter_total)
        else:
            remaining = n_iter_total
            first_block = True
            last_best = None
            iters_done = 0
            while remaining > 0:
                block = min(patience, remaining)
                optimizer.maximize(
                    init_points=self.init_points if first_block else 0,
                    n_iter=block,
                )
                first_block = False
                remaining -= block
                iters_done += block

                current_best = optimizer.max["target"]
                if (
                    last_best is not None
                    and iters_done >= min_iterations
                    and abs(current_best - last_best) < tol
                ):
                    break
                last_best = current_best

        best = optimizer.max["params"]
        return np.array([best[name] for name in names])

    def config_repr(self) -> str:
        """Returns a string encoding the search bounds."""
        return f"BayesianOptimizer(bounds={self.bounds})"
