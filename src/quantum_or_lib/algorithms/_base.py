"""
quantum_or_lib/algorithms/_base.py

Abstract base class for all algorithms.
Not part of the public API.
"""

from abc import ABC, abstractmethod
from quantum_or_lib.algorithms._result import OptimizationResult


class BaseAlgorithm(ABC):
    """
    Minimal contract every algorithm must satisfy.

    Every algorithm receives a problem and a runner at construction.
    The runner is responsible for circuit execution and expectation
    value estimation — the algorithm never touches a backend directly.
    """

    def __init__(self, problem, runner):
        """
        Args:
            problem: QuantumOptimizationProblem instance with the
                     appropriate algorithm mixin implemented.
            runner:  runner instance providing execute() and
                     expectation_value() methods.
        """
        self.problem = problem
        self.runner = runner
        if hasattr(problem, "backend") and hasattr(runner, "expected_backend"):
            if problem.backend != runner.expected_backend:
                raise ValueError(
                    f"Problem backend '{problem.backend}' does not match "
                    f"runner backend '{runner.expected_backend}'."
                )

    @abstractmethod
    def run(self, *args, verbose: bool = False, **kwargs) -> OptimizationResult:
        """
        Runs the algorithm and returns a unified OptimizationResult.

        Args:
            *args:          algorithm-specific positional arguments.
            verbose:        if True, prints full iteration details.
                            if False, only a progress bar is shown.
            **kwargs:       algorithm-specific keyword arguments.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, and optimal_params populated.
        """
        pass
