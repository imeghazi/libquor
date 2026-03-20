"""
quantum_or_lib/algorithms/_base.py

Abstract base class for all algorithms.
Not part of the public API.
"""

from abc import ABC, abstractmethod
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.circuit import QCircuit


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
    def run(
        self, *args, output_level: OutputLevel = OutputLevel.COMPACT, **kwargs
    ) -> OptimizationResult:
        """
        Runs the algorithm and returns a unified OptimizationResult.

        Args:
            *args:        algorithm-specific positional arguments.
            output_level: OutputLevel.COMPACT  — progress bar only (default).
                          OutputLevel.VERBOSE  — progress bar + iteration details.
                          OutputLevel.DEBUG    — everything including raw values.
            **kwargs:     algorithm-specific keyword arguments.
        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, and optimal_params populated.
        """
        pass

    @abstractmethod
    def build_circuit(self, *args, **kwargs) -> QCircuit:
        """
        Builds and returns the algorithm circuit without executing it.
        Useful for inspection, drawing, and debugging.

        Args:
            *args/**kwargs: algorithm-specific parameters (same as run()).

        Returns:
            QCircuit ready to draw, inspect, or pass to a runner manually.
        """
        pass
