"""
quantum_or_lib/algorithms/optimizers/_base.py

BaseOptimizer — interface every parameter optimizer implements.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from quantum_or_lib.algorithms._result import EvalResult


class BaseOptimizer(ABC):
    """
    Interface contract for parameter optimizers used by variational algorithms
    (FVQE, QAOA, VQE).

    Subclassing this base class is a convenience, not a requirement: any object
    exposing a compatible `optimize()` method works, since algorithms call it
    via duck typing without isinstance checks. This makes it straightforward
    to plug in a custom optimizer defined outside the library.
    """

    @property
    def num_eval_overhead(self) -> int:
        """
        Number of extra evaluator calls this optimizer performs before/
        outside its `num_iterations` optimization steps (e.g. warm-up
        sampling). Used by callers to size progress bars correctly.
        Defaults to 0 — override for optimizers with a warm-up phase.
        """
        return 0

    @abstractmethod
    def optimize(
        self,
        evaluator: Callable[[np.ndarray], EvalResult],
        theta0: np.ndarray,
        num_iterations: int,
        callback: Callable[[np.ndarray, EvalResult], None] | None = None,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
    ) -> np.ndarray:
        """
        Runs the optimization loop and returns the optimized parameters.

        Args:
            evaluator:      callable(theta) -> EvalResult. Executes the
                            circuit for the given parameters and returns the
                            objective value plus any algorithm-specific
                            extras.
            theta0:         initial parameter array.
            num_iterations: hard upper bound on the number of optimizer
                            update steps (and therefore evaluator calls,
                            modulo `num_eval_overhead`). Implementations must
                            not exceed this budget.
            callback:       optional callable(theta, result) invoked after
                            each evaluator call, used for logging and
                            progress bars.
            tol:            plateau-detection threshold. If set, the
                            optimizer stops before `num_iterations` once the
                            objective (`result.cost`) has varied by less than
                            `tol` (max - min) over the last `patience`
                            steps. If None (default), early stopping is
                            disabled and the loop always runs the full
                            `num_iterations`.
            patience:       size of the sliding window, in steps, used for
                            plateau detection. Ignored if `tol` is None.
            min_iterations: minimum number of steps to run before early
                            stopping is allowed to trigger, regardless of
                            plateau detection. Ignored if `tol` is None.

        Returns:
            Optimized parameter array, same shape as theta0.
        """

    def config_repr(self) -> str:
        """
        Stable string representation used to build the experiment config_id
        hash. Override to include hyperparameters that should distinguish
        two runs (e.g. learning rate, method name).

        Returns:
            String uniquely describing this optimizer's configuration.
        """
        return self.__class__.__name__
