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
    from quantum_or_lib.ansatz.ry_brickwork import ry_brickwork_ansatz
    from quantum_or_lib.core.output import OutputLevel

    algorithm = FVQE(
        problem=my_problem,
        runner=my_runner,
        ansatz=ry_brickwork_ansatz,
        cost_fn=lambda bits: my_cost(bits),
    )
    result = algorithm.run(p=3, num_iterations=100, num_shots=1024,
                           output_level=OutputLevel.VERBOSE)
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
    FVQE with injectable ansatz and cost function.

    Uses the parameter shift rule to estimate gradients of the filtered
    cost expectation, with a natural gradient learning rate.

    The ansatz callable must have signature:
        ansatz(qc: QCircuit, theta: np.ndarray, num_qubits: int, p: int) -> None
    """

    def __init__(self, problem, runner, ansatz):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing FVQEMixin.
            runner:    runner providing execute(circuit, shots) -> counts.
            ansatz:    callable(qc, theta, num_qubits, p) -> None.
            decode_fn: optional callable(bitstring: str) -> any.
                       If None, raw bitstring is passed to cost_fn.

        Raises:
            TypeError: if problem does not implement FVQEMixin.
        """
        if not isinstance(problem, FVQEMixin):
            raise TypeError(
                f"FVQE requires the problem to implement FVQEMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.ansatz = ansatz

    def run(
        self,
        p: int = 1,
        num_iterations: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        tau: int = None,
        state_prep=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Runs FVQE optimisation.

        Args:
            p:              number of ansatz layers.
            num_iterations: total number of gradient update steps.
            num_shots:      number of shots per circuit execution.
            initial_params: initial theta, shape (num_qubits * p,).
            tau:            filter exponent. If None, uses problem.get_filter_order().
            state_prep:     optional state preparation callable.
            output_level:   OutputLevel.SILENT   — completely silent (for benchmarks).
                            OutputLevel.COMPACT  — progress bar only (default).
                            OutputLevel.VERBOSE  — progress bar + per-iteration details.
                            OutputLevel.DEBUG    — verbose + F values, lr, raw counts.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, optimal_params.

        Raises:
            ValueError: if p <= 0, num_iterations <= 0, or num_shots <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        show_silent = output_level == OutputLevel.SILENT
        show_verbose = output_level in (OutputLevel.VERBOSE, OutputLevel.DEBUG)
        show_debug = output_level == OutputLevel.DEBUG

        if tau is None:
            tau = self.problem.get_filter_order()
        if state_prep is None:
            state_prep = self.problem.get_state_preparation

        n = self.problem.num_qubits

        if initial_params is None:
            hints = self.problem.get_ansatz_parameters()
            theta = hints.get(
                "initial_params", np.random.uniform(0, 2 * math.pi, n * p)
            )
        else:
            theta = np.copy(initial_params)

        energy_history = []

        if not show_silent:
            print(f"\n[FVQE — {self.problem.name}]")

        if show_verbose and not show_silent:
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {len(theta)}  |  tau: {tau}  |  Iterations: {num_iterations}"
            )
            print(f"Initial parameters : {theta}")

        if show_debug and not show_silent:
            circuit = self.build_circuit(theta, p, state_prep)
            circuit.draw(filename="./img/circuit-fvqe.png", scale=0.2)

        num_params = len(theta)
        symbolic_names = [f"th_{i}" for i in range(num_params)]
        parameters = [Parameter(symbolic_names[i]) for i in range(num_params)]
        abstract_qc = self._build_circuit(state_prep, parameters, n, p)
        compiled_qc = self.runner.compile(abstract_qc)
        def get_bindings(values_array):
            return {symbolic_names[j]: values_array[j] for j in range(num_params)}
        
        with tqdm(
            total=num_iterations,
            desc="  Optimising",
            unit="iter",
            bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}]",
            disable=show_silent,
        ) as pbar:
            for iteration in range(num_iterations):
                prev_theta = np.copy(theta)
                counts = self.runner.execute_compiled(
                    compiled_qc, 
                    get_bindings(prev_theta), 
                    num_shots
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

                # Step 2: parameter shift gradient
                for i in range(len(theta)):
                    prev_theta[i] += math.pi / 2
                    counts_plus = self.runner.execute_compiled(
                        compiled_qc, 
                        get_bindings(prev_theta), 
                        num_shots
                    )
                    F_plus = (
                        sum(
                            occur
                            * (self.problem.cost(self.problem.decode(b)) ** (-tau))
                            for b, occur in counts_plus.items()
                        )
                        / num_shots
                    )
                    prev_theta[i] -= math.pi / 2

                    prev_theta[i] -= math.pi / 2
                    counts_minus = self.runner.execute_compiled(
                        compiled_qc, 
                        get_bindings(prev_theta), 
                        num_shots
                    )
                    F_minus = (
                        sum(
                            occur
                            * (
                                self.problem.cost(
                                    self.problem.decode(b)
                                ) 
                                ** (-tau)
                            )
                            for b, occur in counts_minus.items()
                        )
                        / num_shots
                    )
                    prev_theta[i] += math.pi / 2

                    grad = -((F_plus - F_minus) / denom)
                    theta[i] = prev_theta[i] - lr * grad

                best_this = min(
                    counts,
                    key=lambda b: self.problem.cost(self.problem.decode(b)),
                )
                best_cost_this = self.problem.cost(self.problem.decode(best_this))

                pbar.set_postfix(avg=f"{avg_cost:.3f}", best=f"{best_cost_this:.3f}")

                if show_verbose:
                    tqdm.write(
                        f"  [Iter {iteration + 1:4d}/{num_iterations}]  "
                        f"avg={avg_cost:.4f}  "
                        f"best={best_this} (cost={best_cost_this:.4f})"
                    )
                if show_debug:
                    tqdm.write(
                        f"    F={filtered_F:.6f}  lr={lr:.4f}  "
                        f"denom={denom:.6f}  "
                        f"counts={dict(list(counts.items())[:5])}{'...' if len(counts) > 5 else ''}"
                    )

                pbar.update(1)

        final_counts = self.runner.execute_compiled(
            compiled_qc, 
            get_bindings(theta), 
            num_shots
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

    def _build_circuit(self, state_prep, theta: np.ndarray, n: int, p: int):
        """
        Builds the FVQE circuit: state preparation followed by the ansatz.

        Args:
            state_prep: callable returning the initial state QCircuit.
            theta:      parameter array, shape (n * p,).
            n:          number of qubits.
            p:          number of ansatz layers.

        Returns:
            QCircuit with state preparation and ansatz applied.
        """
        decision_qubits = self.problem.num_decision_qubits

        qc = state_prep()
        self.ansatz(qc, theta, n, p)
        qc.measure_all(
            qubits=range(decision_qubits),
            clbits=range(decision_qubits),
        )
        return qc

    def build_circuit(self, theta: np.ndarray, p: int, state_prep=None) -> QCircuit:
        if state_prep is None:
            state_prep = self.problem.get_state_preparation
        return self._build_circuit(state_prep, theta, self.problem.num_qubits, p)
