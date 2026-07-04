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
    result = algorithm.run(p=3, num_iterations=100, num_shots=1024)

    # Override ansatz or state_prep for a specific run (e.g. benchmarking):
    result = algorithm.run(p=3, ansatz=custom_ansatz, state_prep=warm_start)
"""

import math
import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter


class FVQE(BaseAlgorithm):
    """
    FVQE with parameter shift rule gradients and natural gradient learning rate.

    The ansatz and state preparation are resolved in priority order:
        1. Explicit argument passed to run()  — for benchmarking / prototyping.
        2. Problem default via get_ansatz() / get_state_preparation().
    """

    def __init__(self, problem, runner):
        """
        Args:
            problem: QuantumOptimizationProblem implementing FVQEMixin.
            runner:  runner providing compile(), execute_compiled().

        Raises:
            TypeError: if problem does not implement FVQEMixin.
        """
        if not isinstance(problem, FVQEMixin):
            raise TypeError(
                f"FVQE requires the problem to implement FVQEMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)

    def run(
        self,
        p: int = 1,
        num_iterations: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        tau: int = None,
        ansatz: callable = None,
        state_prep: callable = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Runs FVQE optimisation.

        Args:
            p:              number of ansatz layers.
            num_iterations: total number of gradient update steps.
            num_shots:      number of shots per circuit execution.
            initial_params: initial theta, shape (num_qubits * p,).
                            Defaults to problem.get_initial_params(p).
            tau:            filter exponent. Defaults to problem.get_filter_order().
            ansatz:         callable(qc, theta, num_qubits, p) -> None.
                            Defaults to problem.get_ansatz().
            state_prep:     callable() -> QCircuit.
                            Defaults to problem.get_state_preparation.
            output_level:   OutputLevel.SILENT  — no output (benchmarks).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + per-iteration details.
                            OutputLevel.DEBUG   — verbose + F values, lr, raw counts.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, optimal_params.

        Raises:
            ValueError: if p, num_iterations, or num_shots are not positive.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        # Resolve run-level overrides vs problem defaults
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

        if not show_silent:
            print(f"\n[FVQE — {self.problem.name}]")
        if show_verbose:
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {num_params}"
                f"  |  tau: {tau}  |  Iterations: {num_iterations}"
            )
            print(f"Initial parameters: {theta}")

        # Build and compile symbolic circuit once
        symbolic_names = [f"th_{i}" for i in range(num_params)]
        parameters = [Parameter(symbolic_names[i]) for i in range(num_params)]
        abstract_qc = self._build_circuit(state_prep, parameters, n, p, ansatz)
        compiled_qc = self.runner.compile(abstract_qc)

        def bindings(values: np.ndarray) -> dict:
            return {symbolic_names[i]: values[i] for i in range(num_params)}

        with tqdm(
            total=num_iterations,
            desc="  Optimising",
            unit="iter",
            bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}]",
            disable=show_silent,
        ) as pbar:
            for iteration in range(num_iterations):
                counts = self.runner.execute_compiled(
                    compiled_qc, bindings(theta), num_shots
                )

                avg_cost = 0.0
                filtered_F = 0.0
                for bitstring, occur in counts.items():
                    prob = occur / num_shots
                    cost = self.problem.cost(self.problem.decode(bitstring))
                    avg_cost += prob * cost
                    filtered_F += occur * (cost ** (-tau))
                filtered_F /= num_shots

                energy_history.append(avg_cost)

                denom = 4 * math.sqrt(filtered_F**2)
                if denom == 0:
                    if not show_silent:
                        tqdm.write("  Warning: zero denominator — skipping update.")
                    pbar.update(1)
                    continue

                lr = denom / filtered_F

                # Parameter shift gradient
                shifted = np.copy(theta)
                for i in range(num_params):
                    shifted[i] += math.pi / 2
                    counts_plus = self.runner.execute_compiled(
                        compiled_qc, bindings(shifted), num_shots
                    )
                    F_plus = (
                        sum(
                            occur
                            * (self.problem.cost(self.problem.decode(b)) ** (-tau))
                            for b, occur in counts_plus.items()
                        )
                        / num_shots
                    )
                    shifted[i] -= math.pi  # net: theta[i] - pi/2

                    counts_minus = self.runner.execute_compiled(
                        compiled_qc, bindings(shifted), num_shots
                    )
                    F_minus = (
                        sum(
                            occur
                            * (self.problem.cost(self.problem.decode(b)) ** (-tau))
                            for b, occur in counts_minus.items()
                        )
                        / num_shots
                    )
                    shifted[i] += math.pi / 2  # restore

                    grad = -((F_plus - F_minus) / denom)
                    theta[i] = theta[i] - lr * grad

                best_bitstring_iter = min(
                    counts, key=lambda b: self.problem.cost(self.problem.decode(b))
                )
                best_cost_iter = self.problem.cost(
                    self.problem.decode(best_bitstring_iter)
                )

                pbar.set_postfix(avg=f"{avg_cost:.3f}", best=f"{best_cost_iter:.3f}")

                if show_verbose:
                    tqdm.write(
                        f"  [Iter {iteration + 1:4d}/{num_iterations}]  "
                        f"avg={avg_cost:.4f}  "
                        f"best={best_bitstring_iter} (cost={best_cost_iter:.4f})"
                    )
                if show_debug:
                    tqdm.write(
                        f"    F={filtered_F:.6f}  lr={lr:.4f}  denom={denom:.6f}  "
                        f"counts={dict(list(counts.items())[:5])}"
                        f"{'...' if len(counts) > 5 else ''}"
                    )
                pbar.update(1)

        # Final evaluation
        final_counts = self.runner.execute_compiled(
            compiled_qc, bindings(theta), num_shots
        )
        best_bitstring = min(
            final_counts, key=lambda b: self.problem.cost(self.problem.decode(b))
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
            counts=final_counts,
            energy_history=energy_history,
            optimal_params=theta,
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
