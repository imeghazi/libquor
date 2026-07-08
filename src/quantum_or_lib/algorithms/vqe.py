"""
quantum_or_lib/algorithms/vqe.py

Variational Quantum Eigensolver (VQE).

Reference: Peruzzo et al. (2014) — "A variational eigenvalue solver on a photonic chip"

Usage:

    from quantum_or_lib.algorithms.vqe import VQE
    from quantum_or_lib.ansatz.ry_brickwork import ry_brickwork_ansatz
    from quantum_or_lib.core.output import OutputLevel
    from scipy.optimize import minimize

    algorithm = VQE(
        problem=my_problem,
        runner=my_runner,
        ansatz=ry_brickwork_ansatz,
        optimizer=lambda f, x0, maxiter=None: minimize(f, x0, method='COBYLA'),
    )
    result = algorithm.run(p=3, num_shots=1024, output_level=OutputLevel.DEBUG)
"""

import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult, EvalResult
from quantum_or_lib.core.mixins.vqe import VQEMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer


class VQE(BaseAlgorithm):
    """
    VQE with injectable ansatz and classical optimizer.

    The ansatz callable must have signature:
        ansatz(qc: QCircuit, theta: np.ndarray, num_qubits: int, p: int) -> None
    """

    def __init__(self, problem, runner, ansatz, optimizer=None):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing VQEMixin.
            runner:    runner providing execute() and expectation_value().
            ansatz:    callable(qc, theta, num_qubits, p) -> None.
            optimizer: callable(objective_fn, initial_params, maxiter=None) -> result.

        Raises:
            TypeError: if problem does not implement VQEMixin.
        """
        if not isinstance(problem, VQEMixin):
            raise TypeError(
                f"VQE requires the problem to implement VQEMixin "
                f"(get_hamiltonian). Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.ansatz = ansatz
        self.optimizer = optimizer or ScipyOptimizer(method="COBYLA")

    def run(
        self,
        p: int = 1,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        state_prep=None,
        max_eval: int = None,
        optimizer=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Runs VQE optimisation.

        Args:
            p:              number of ansatz layers.
            num_shots:      number of shots for final sampling.
            initial_params: initial theta, shape (num_qubits * p,).
            state_prep:     optional state preparation callable.
            max_eval:       budget on the total number of calls. Used for progress bar when set.
            optimizer:      BaseOptimizer instance.
                            Defaults to the instance's optimizer.
            output_level:   OutputLevel.SILENT  — no output (benchmarks).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + per-iteration details.
                            OutputLevel.DEBUG   — verbose + F values, lr, raw counts.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, optimal_params.

        Raises:
            ValueError: if p <= 0, num_shots <= 0, or maxiter <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if max_eval is not None and max_eval <= 0:
            raise ValueError(f"maxiter must be positive, got {max_eval}.")

        show_silent = output_level == OutputLevel.SILENT
        show_verbose = output_level in (OutputLevel.VERBOSE, OutputLevel.DEBUG)
        show_debug = output_level == OutputLevel.DEBUG

        optimizer = optimizer or self.optimizer
        n = self.problem.num_qubits

        if state_prep is None:
            state_prep = self.problem.get_state_preparation
        if initial_params is None:
            hints = self.problem.get_ansatz_parameters()
            initial_params = hints.get(
                "initial_params", np.random.uniform(0, 2 * np.pi, n * p)
            )

        hamiltonian = self.problem.get_hamiltonian()
        energy_history = []

        print(f"\n[VQE — {self.problem.name}]")
        if show_verbose:
            maxeval_str = str(max_eval) if max_eval is not None else "until convergence"
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {n * p}  |  Shots: {num_shots}  |  Max calls: {maxeval_str}"
            )

        if show_debug:
            circuit = self.build_circuit(state_prep, initial_params, n, p)
            circuit.draw(output="mpl", filename="./img/circuit-vqe.png", scale=0.2)

        pbar = tqdm(
            total=max_eval,
            desc="  Optimising",
            disable=False,
        )

        def evaluate(theta) -> EvalResult:
            circuit = self._build_circuit(state_prep, theta, n, p)
            energy = self.runner.expectation_value(circuit, hamiltonian)
            return EvalResult(cost=float(energy))

        def log_callback(theta, result):
            energy_history.append(result.cost)
            pbar.set_postfix(energy=f"{result.cost:.4f}")
            pbar.update(1)

        optimal_params = optimizer.optimize(
            evaluate, initial_params, max_eval, callback=log_callback
        )
        pbar.close()

        final = evaluate(optimal_params)
        best_bitstring = min(
            final.counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        best_cost = self.problem.cost(self.problem.decode(best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {best_bitstring}  |  Energy: {best_cost:.4f}")
            print(f"  Optimizer calls: {len(energy_history)}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            best_bitstring=best_bitstring,
            best_cost=best_cost,
            counts=final.counts,
            energy_history=energy_history,
            optimal_params=optimal_params,
        )

    def _build_circuit(self, state_prep, theta: np.ndarray, n: int, p: int):
        """
        Builds the VQE circuit: state preparation followed by the ansatz.

        Args:
            state_prep: callable returning the initial state QCircuit.
            theta:      parameter array, shape (n * p,).
            n:          number of qubits.
            p:          number of ansatz layers.

        Returns:
            QCircuit with state preparation and ansatz applied.
        """
        qc = state_prep()
        self.ansatz(qc, theta, n, p)
        return qc

    def build_circuit(self, theta: np.ndarray, p: int, state_prep=None) -> QCircuit:
        if state_prep is None:
            state_prep = self.problem.get_state_preparation
        return self._build_circuit(state_prep, theta, self.problem.num_qubits, p)
