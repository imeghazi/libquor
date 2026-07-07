from abc import ABC, abstractmethod
import numpy as np
from typing import Callable, Optional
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

    @abstractmethod
    def optimize(
        self,
        evaluator: Callable[[np.ndarray], EvalResult],
        theta0: np.ndarray,
        num_iterations: int,
        callback: Optional[Callable[[np.ndarray, EvalResult], None]] = None,
    ) -> np.ndarray:
        """
        Runs the optimization loop and returns the optimized parameters.

        Args:
            evaluator: callable(theta) -> EvalResult. Executes the circuit
                       for the given parameters and returns the objective
                       value plus any algorithm-specific extras.
            theta0:    initial parameter array.
            num_iterations: budget for the optimizer (meaning is
                       optimizer-specific: gradient steps, function
                       evaluations, etc.).
            callback:  optional callable(theta, result) invoked after each
                       evaluator call, used for logging and progress bars.

        Returns:
            Optimized parameter array, same shape as theta0.
        """

    def config_repr(self) -> str:
        """
        Stable string representation used to build the benchmark config_id
        hash. Override to include hyperparameters that should distinguish
        two runs (e.g. learning rate, method name).

        Returns:
            String uniquely describing this optimizer's configuration.
        """
        return self.__class__.__name__