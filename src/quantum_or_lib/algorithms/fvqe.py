"""
quantum_or_lib/algorithms/fvqe.py

Filtering Variational Quantum Eigensolver (FVQE).

Minimises a filtered cost expectation using the parameter shift rule as
the gradient estimator and a natural gradient learning rate derived from
the filter norm.

Reference: Amaro et al. (2022) — "Filtering variational quantum algorithms
for combinatorial optimisation"

Usage:

    from quantum_or_lib.algorithms.fvqe import FVQE

    algorithm = FVQE(problem=my_problem, runner=my_runner)
    result = algorithm.run(p=3, max_eval=100, num_shots=1024)

    # Override ansatz or state_prep for a specific run (e.g. benchmarking):
    result = algorithm.run(p=3, ansatz=custom_ansatz, state_prep=warm_start)
"""

import math
import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult, EvalResult
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.algorithms.optimizers.f_natural_gradient import (
    FilteredNaturalGradient,
)
from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import (
    ParameterShift,
)


class FVQE(BaseAlgorithm):
    """
    FVQE with parameter shift rule gradients and natural gradient learning rate.

    The ansatz and state preparation are resolved in priority order:
        1. Explicit argument passed to run()  — for benchmarking / prototyping.
        2. Problem default via get_ansatz() / get_state_preparation().
    """

    def __init__(self, problem, runner, optimizer=None):
        """
        Args:
            problem: QuantumOptimizationProblem implementing FVQEMixin.
            runner:  runner providing compile(), execute_compiled().
            optimizer: BaseOptimizer instance. Defaults to FilteredNaturalGradient(ParameterShift()),
                    the algorithm's native update rule from Amaro et al. (2022).

        Raises:
            TypeError: if problem does not implement FVQEMixin.
        """
        if not isinstance(problem, FVQEMixin):
            raise TypeError(
                f"FVQE requires the problem to implement FVQEMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.optimizer = optimizer or FilteredNaturalGradient(ParameterShift())

    def run(
        self,
        p: int = 1,
        max_eval: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        tau: int = None,
        ansatz: callable = None,
        state_prep: callable = None,
        optimizer=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
    ) -> OptimizationResult:
        """
        Runs FVQE optimisation.

        Args:
            p:              number of ansatz layers.
            max_eval:       budget on the total number of calls. Used for progress bar when set.
            num_shots:      number of shots per circuit execution.
            initial_params: initial theta, shape (num_qubits * p,).
                            Defaults to problem.get_initial_params(p).
            tau:            filter exponent. Defaults to problem.get_filter_order().
            ansatz:         callable(qc, theta, num_qubits, p) -> None.
                            Defaults to problem.get_ansatz().
            state_prep:     callable() -> QCircuit.
                            Defaults to problem.get_state_preparation.
            optimizer:      BaseOptimizer instance.
                            Defaults to the instance's optimizer.
            output_level:   OutputLevel.SILENT  — no output (benchmarks).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + per-iteration details.
                            OutputLevel.DEBUG   — verbose + F values, lr, raw counts.
            tol:            plateau-detection threshold. If set, optimization
                            may stop before `max_eval` once the average cost
                            has varied by less than `tol` (max - min) over the
                            last `patience` iterations. None (default) disables
                            early stopping.
            patience:       size of the sliding window, in iterations, used for
                            plateau detection. Ignored if `tol` is None.
            min_iterations: minimum number of iterations to run before early
                            stopping is allowed to trigger. Ignored if `tol`
                            is None.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, optimal_params.

        Raises:
            ValueError: if p, max_eval, or num_shots are not positive.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if max_eval <= 0:
            raise ValueError(f"max_eval must be positive, got {max_eval}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        optimizer = optimizer or self.optimizer

        tau = tau if tau is not None else self.problem.get_filter_order()
        ansatz = ansatz if ansatz is not None else self.problem.get_ansatz()
        state_prep = (
            state_prep
            if state_prep is not None
            else type(self.problem).get_fvqe_state_preparation
        )
        theta = (
            np.copy(initial_params)
            if initial_params is not None
            else self.problem.get_initial_params(p)
        )

        show_silent = output_level == OutputLevel.SILENT
        show_verbose = output_level in (OutputLevel.VERBOSE, OutputLevel.DEBUG)
        show_debug = output_level == OutputLevel.DEBUG

        n = self.problem.num_qubits
        num_params = len(theta)
        energy_history = []
        counts_history = []

        if not show_silent:
            print(f"\n[FVQE — {self.problem.name}]")
        if show_verbose:
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {num_params}"
                f"  |  tau: {tau}  |  Iterations: {max_eval}"
            )
            print(f"Initial parameters: {theta}")

        # Build and compile symbolic circuit once
        symbolic_names = [f"th_{i}" for i in range(num_params)]
        parameters = [Parameter(symbolic_names[i]) for i in range(num_params)]
        symbolic_circuit = self._build_circuit(state_prep, parameters, n, p, ansatz)
        compiled_circuit = self.runner.compile(symbolic_circuit)

        if show_debug:
            if self.runner.__class__.__name__ == "AerRunner":
                print(compiled_circuit.native)
            else:
                raise TypeError(
                    f"print not supported with {self.runner.__class__.__name__}"
                    "\nTry with AerRunner."
                )

        pbar = tqdm(
            total=max_eval,
            desc="  Optimising",
            disable=show_silent,
        )

        def param_bindings(values: np.ndarray) -> dict:
            return {symbolic_names[i]: values[i] for i in range(num_params)}

        def evaluate(theta) -> EvalResult:
            counts = self.runner.execute_compiled(
                compiled_circuit, param_bindings(theta), num_shots
            )
            avg_cost, filtered_F = 0.0, 0.0
            for b, occur in counts.items():
                prob = occur / num_shots
                cost = self.problem.cost(self.problem.decode(b))
                avg_cost += prob * cost
                filtered_F += occur * (cost ** (-tau))
            filtered_F /= num_shots
            return EvalResult(
                cost=avg_cost, counts=counts, extra={"filtered_F": filtered_F}
            )

        def log_callback(theta, result):
            energy_history.append(result.cost)
            counts_history.append(result.counts)
            pbar.set_postfix(avg=f"{result.cost:.3f}")
            if show_verbose:
                tqdm.write(f"  avg={result.cost:.4f}")
            if show_debug:
                tqdm.write(f"    F={result.extra['filtered_F']:.6f}")
            pbar.update(1)

        optimal_params = optimizer.optimize(
            evaluate,
            theta,
            max_eval,
            callback=log_callback,
            tol=tol,
            patience=patience,
            min_iterations=min_iterations,
        )
        pbar.close()

        final = evaluate(optimal_params)
        best_bitstring = min(
            final.counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        best_cost = self.problem.cost(self.problem.decode(best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {best_bitstring}  |  Cost: {best_cost:.4f}")
            print(f"  Final avg cost: {energy_history[-1]:.4f}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            best_bitstring=best_bitstring,
            best_cost=best_cost,
            counts=final.counts,
            counts_history=counts_history,
            energy_history=energy_history,
            optimal_params=optimal_params,
        )

    def _build_circuit(
        self,
        state_prep: callable,
        theta,
        n: int,
        p: int,
        ansatz: callable,
    ) -> QCircuit:
        """
        Builds the FVQE circuit: state preparation followed by the ansatz.

        Args:
            state_prep: callable() -> QCircuit.
            theta:      parameter array or list of Parameter objects.
            n:          number of qubits.
            p:          number of ansatz layers.
            ansatz:     callable(qc, theta, n, p) -> None.

        Returns:
            QCircuit with state preparation, ansatz, and measurements.
        """
        qc = state_prep(self.problem)
        ansatz(qc, theta, n, p)
        decision_qubits = self.problem.num_decision_qubits
        qc.measure_all(
            qubits=range(decision_qubits),
            clbits=range(decision_qubits),
        )
        return qc

    def build_circuit(
        self,
        theta: np.ndarray,
        p: int,
        ansatz: callable = None,
        state_prep: callable = None,
    ) -> QCircuit:
        """
        Public helper: builds a concrete FVQE circuit from a parameter array.
        Follows the same resolution order as run().

        Args:
            theta:      concrete parameter values, shape (num_qubits * p,).
            p:          number of layers.
            ansatz:     optional override for the ansatz.
            state_prep: optional override for state preparation.

        Returns:
            QCircuit ready for execution or drawing.
        """
        ansatz = ansatz if ansatz is not None else self.problem.get_ansatz()
        state_prep = (
            state_prep
            if state_prep is not None
            else type(self.problem).get_fvqe_state_preparation
        )
        return self._build_circuit(
            state_prep, theta, self.problem.num_qubits, p, ansatz
        )
