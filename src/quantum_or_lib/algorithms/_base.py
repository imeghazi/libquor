"""
quantum_or_lib/algorithms/_base.py

Abstract base class for all algorithms.
Not part of the public API.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import final

import numpy as np
from tqdm import tqdm

from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.output import OutputLevel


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
        if (
            hasattr(problem, "backend")
            and hasattr(runner, "expected_backend")
            and problem.backend != runner.expected_backend
        ):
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
            OptimizationResult with final_best_bitstring, final_best_cost,
            final_counts, histories and final_params populated.
        """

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


class VariationalAlgorithm(BaseAlgorithm):
    """
    Base class for algorithms driven by an evaluate(theta) -> EvalResult
    function passed to an optimizer (FVQE, QAOA, VQE).

    evaluate() accepts one parameter array or several (a list, or a 2-D
    array with one point per row), like runner.execute_compiled: several
    points give the list of what one call per point would give, in order.
    Subclasses implement `_evaluate(thetas)` for a (B, n_params) array, and
    may run the points together (FVQE: one execute_compiled for all of
    them) or one by one (QAOA, VQE).

    `_optimize()` runs the shared optimizer loop: circuit-execution
    counting, history logging, and calling into the optimizer. This
    guarantees circuit execution counts are always correct regardless of
    which optimizer or gradient estimator is used, since every path to the
    runner goes through the same wrapped `evaluate` (one execution per
    point).
    """

    #: Keep the measurement counts of every iteration in
    #: histories["counts_history"]. Large on long runs (one counts dict per
    #: iteration, held in memory until run() returns); Experiment sets it
    #: from metrics.counts_history so unrecorded counts are never kept.
    record_counts_history: bool = True

    @final
    def evaluate(self, theta: np.ndarray | list) -> EvalResult | list[EvalResult]:
        """
        Executes the circuit for the given parameters and returns the
        objective value plus any algorithm-specific extras.

        Args:
            theta: parameter array, or several (a list of arrays or a 2-D
                   array, one point per row).

        Returns:
            EvalResult with cost, best_cost, counts, and extra populated
            as relevant to the algorithm; for several points, the list of
            EvalResults, in order.
        """
        thetas = np.asarray(theta, dtype=float)
        if thetas.ndim == 1:
            return self._evaluate(thetas[None, :])[0]
        return self._evaluate(thetas)

    @abstractmethod
    def _evaluate(self, thetas: np.ndarray) -> list[EvalResult]:
        """
        evaluate() at every row of thetas, (B, n_params), in order.

        Returns:
            One EvalResult per row.
        """

    def _optimize(
        self,
        optimizer,
        theta0: np.ndarray,
        max_eval: int,
        tol: float | None,
        patience: int,
        min_iterations: int,
        pbar: tqdm,
        show_verbose: bool,
        show_debug: bool,
        extra_log: Callable | None = None,
        plateau: str = "energy",
    ) -> tuple[np.ndarray, dict]:
        """
        Runs the shared optimizer loop, wrapping self.evaluate to count
        circuit executions and record histories.

        Args:
            optimizer:      BaseOptimizer instance.
            theta0:         initial parameter array.
            max_eval:       max number of optimizer update steps.
            tol/patience/min_iterations: plateau early-stopping controls,
                            forwarded to the optimizer.
            pbar:           progress bar to update per step.
            show_verbose/show_debug: output verbosity flags.
            extra_log:      optional callable(result) invoked inside the
                            callback for algorithm-specific logging (e.g.
                            printing filtered_F for FVQE).
            plateau:        plateau metric ("energy" or "best"), forwarded
                            to the optimizer only when not "energy", so
                            custom optimizers without the argument still work.

        Returns:
            (optimal_params, histories) where histories is a dict with
            keys "energy_history", "best_cost_history",
            "n_circuit_executions_history" and, if record_counts_history,
            "counts_history".
        """
        energy_history = []
        counts_history = []
        best_cost_history = []
        n_circuit_executions_history = []

        exec_counter = {"n": 0}
        last_count = {"n": 0}

        def counted_evaluate(theta):
            """Evaluate one point or several, counting one circuit execution per point."""
            exec_counter["n"] += 1 if np.ndim(theta) == 1 else len(theta)
            return self.evaluate(theta)

        def log_callback(theta, result):
            """Per-iteration optimizer callback: records histories and updates progress output."""
            current = exec_counter["n"]
            n_circuit_executions_history.append(current - last_count["n"])
            last_count["n"] = current

            energy_history.append(result.cost)
            if self.record_counts_history:
                counts_history.append(result.counts)
            best_cost_history.append(result.best_cost)
            pbar.set_postfix(avg=f"{result.cost:.3f}")
            if show_verbose:
                tqdm.write(f"  avg={result.cost:.4f}")
            if show_debug and extra_log:
                extra_log(result)
            pbar.update(1)

        optimal_params = optimizer.optimize(
            counted_evaluate,
            theta0,
            max_eval,
            callback=log_callback,
            tol=tol,
            patience=patience,
            min_iterations=min_iterations,
            **({} if plateau == "energy" else {"plateau": plateau}),
        )

        histories = {
            "energy_history": energy_history,
            "best_cost_history": best_cost_history,
            "n_circuit_executions_history": n_circuit_executions_history,
        }
        if self.record_counts_history:
            histories["counts_history"] = counts_history
        return optimal_params, histories
