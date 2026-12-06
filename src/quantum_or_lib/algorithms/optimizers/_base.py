"""
quantum_or_lib/algorithms/optimizers/_base.py

BaseOptimizer — interface every parameter optimizer implements.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from quantum_or_lib.algorithms._result import EvalResult

PLATEAU_METRICS = ("energy", "best")


class PlateauDetector:
    """
    Early-stopping rule shared by the loop-based optimizers.

    metric="energy" (default): stop once `result.cost` (the mean sampled
        cost) has a relative spread (max - min) / max|c| below `tol` over
        the last `patience` steps, i.e. the energy no longer moves.
    metric="best": stop once the best cost seen so far (running minimum of
        `result.best_cost`) has improved by at most `tol` (relative to its
        value `patience` steps ago) over the last `patience` steps, i.e. no
        better solution is being found. Insensitive to shot noise on the mean.

    Disabled when tol is None. Never triggers before `min_iterations` steps.
    """

    def __init__(
        self,
        tol: float | None,
        patience: int = 10,
        min_iterations: int = 0,
        metric: str = "energy",
    ):
        if metric not in PLATEAU_METRICS:
            raise ValueError(
                f"Unknown plateau metric {metric!r}. Available: {list(PLATEAU_METRICS)}"
            )
        self.tol = tol
        self.patience = patience
        self.min_iterations = min_iterations
        self.metric = metric
        self._window: list[float] = []
        self._running_best = float("inf")
        self._steps = 0

    def update(self, result: EvalResult) -> bool:
        """Record one step; return True if the loop should stop now."""
        self._steps += 1
        if self.tol is None:
            return False
        if self.metric == "energy":
            value = result.cost
        else:
            self._running_best = min(self._running_best, result.best_cost)
            value = self._running_best
        # Keep patience + 1 values for "best" (improvement over patience steps),
        # patience values for "energy" (spread over the window).
        size = self.patience + (1 if self.metric == "best" else 0)
        self._window.append(value)
        if len(self._window) > size:
            self._window.pop(0)
        if self._steps < self.min_iterations or len(self._window) < size:
            return False
        if self.metric == "energy":
            spread = max(self._window) - min(self._window)
            scale = max(abs(c) for c in self._window)
            return spread / (scale + 1e-12) < self.tol
        old, new = self._window[0], self._window[-1]
        return (old - new) <= self.tol * abs(old)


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
        plateau: str = "energy",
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
            plateau:        what the plateau check watches: "energy"
                            (default, the rule above) or "best" (the best
                            cost found so far stops improving), see
                            PlateauDetector. Optimizers that only support
                            "energy" raise NotImplementedError otherwise.
                            Callers pass it only when it is not "energy".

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
