"""
quantum_or_lib/algorithms/optimizers/gradients/_base.py

BaseGradientEstimator — interface every gradient estimator implements.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from quantum_or_lib.algorithms._result import EvalResult


class BaseGradientEstimator(ABC):
    """
    Interface contract for gradient estimation strategies (parameter shift,
    finite difference, SPSA, ...), decoupled from how the gradient is used.

    As with BaseOptimizer, subclassing is a convenience: any object exposing
    a compatible `estimate()` method works with gradient-based optimizers
    (e.g. GradientDescent, NaturalGradientFVQE) via duck typing.
    """

    @abstractmethod
    def estimate(
        self,
        evaluator: Callable[[np.ndarray], EvalResult],
        theta: np.ndarray,
        key: str = "cost",
    ) -> np.ndarray:
        """
        Estimates the gradient of a scalar objective with respect to theta.

        Args:
            evaluator: callable(theta) -> EvalResult.
            theta:     point at which to estimate the gradient.
            key:       which scalar to differentiate. "cost" uses
                       EvalResult.cost; any other value looks up
                       EvalResult.extra[key] (e.g. "filtered_F" for FVQE's
                       natural gradient).

        Returns:
            Gradient array, same shape as theta.
        """

    def config_repr(self) -> str:
        """
        Stable string representation used in optimizer config_repr().

        Returns:
            String describing this gradient estimator's configuration.
        """
        return self.__class__.__name__
