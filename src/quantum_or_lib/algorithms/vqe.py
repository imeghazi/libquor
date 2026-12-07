"""
quantum_or_lib/algorithms/vqe.py

Variational Quantum Eigensolver (VQE).

Reference: Peruzzo et al. (2014) — "A variational eigenvalue solver on a photonic chip"

Usage:

    from quantum_or_lib.algorithms.vqe import VQE
    from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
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

from quantum_or_lib.algorithms._base import VariationalAlgorithm
from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.vqe import VQEMixin
from quantum_or_lib.core.output import OutputLevel


class VQE(VariationalAlgorithm):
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
            optimizer: BaseOptimizer instance. Defaults to ScipyOptimizer(method="COBYLA").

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

        # Run-scoped state, set by run() and read by evaluate(). Safe since
        # runs on a given instance are always sequential.
        self._state_prep = None
        self._n = None
        self._p = None
        self._hamiltonian = None

    def _evaluate(self, thetas: np.ndarray) -> list[EvalResult]:
        """
        Evaluates the VQE Hamiltonian expectation value at every row of
        `thetas`, one point after the other. No sampling happens
        mid-optimization, so `best_cost`/`counts` are left unset — only the
        final call after optimization samples bitstrings.
        """
        results = []
        for theta in thetas:
            circuit = self._build_circuit(self._state_prep, theta, self._n, self._p)
            energy = self.runner.expectation_value(circuit, self._hamiltonian)
            results.append(EvalResult(cost=float(energy)))
        return results

    def run(
        self,
        p: int = 1,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        state_prep=None,
        max_eval: int | None = None,
        optimizer=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
    ) -> OptimizationResult:
        """
        Runs VQE optimisation.

        Args:
            p:              number of ansatz layers.
            num_shots:      number of shots for final sampling.
            initial_params: initial theta, shape (num_qubits * p,).
            state_prep:     optional state preparation callable.
            max_eval:       budget on the total number of optimizer update
                            steps. Used for progress bar when set.
            optimizer:      BaseOptimizer instance.
                            Defaults to the instance's optimizer.
            output_level:   OutputLevel.SILENT  — no output (experiments).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + per-iteration details.
                            OutputLevel.DEBUG   — verbose + circuit drawing.
            tol:            plateau-detection threshold on the energy
                            expectation value. None (default) disables
                            early stopping.
            patience:       size of the sliding window used for plateau
                            detection. Ignored if `tol` is None.
            min_iterations: minimum number of steps before early stopping
                            is allowed to trigger. Ignored if `tol` is None.

        Returns:
            OptimizationResult with final_best_bitstring, final_best_cost,
            final_counts, histories, final_params.

        Raises:
            ValueError: if p <= 0, num_shots <= 0, or max_eval <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if max_eval is not None and max_eval <= 0:
            raise ValueError(f"max_eval must be positive, got {max_eval}.")

        show_silent = output_level == OutputLevel.SILENT
        show_verbose = output_level in (OutputLevel.VERBOSE, OutputLevel.DEBUG)
        show_debug = output_level == OutputLevel.DEBUG

        optimizer = optimizer or self.optimizer
        self._n = self.problem.num_qubits
        self._p = p

        self._state_prep = (
            state_prep if state_prep is not None else self.problem.get_state_preparation
        )
        if initial_params is None:
            hints = self.problem.get_ansatz_parameters()
            initial_params = hints.get(
                "initial_params", np.random.uniform(0, 2 * np.pi, self._n * p)
            )

        self._hamiltonian = self.problem.get_hamiltonian()

        if not show_silent:
            print(f"\n[VQE — {self.problem.name}]")
        if show_verbose:
            maxeval_str = str(max_eval) if max_eval is not None else "until convergence"
            print(
                f"Qubits: {self._n}  |  Layers: {p}  |  Params: {self._n * p}  "
                f"|  Shots: {num_shots}  |  Max calls: {maxeval_str}"
            )

        if show_debug:
            circuit = self.build_circuit(initial_params, p, self._state_prep)
            circuit.draw(output="mpl", filename="./img/circuit-vqe.png", scale=0.2)

        pbar = tqdm(total=max_eval, desc="  Optimising", disable=show_silent)

        optimal_params, histories = self._optimize(
            optimizer,
            initial_params,
            max_eval,
            tol,
            patience,
            min_iterations,
            pbar,
            show_verbose,
            show_debug,
        )
        pbar.close()

        # Final sampling with measurements — evaluate() only computes an
        # expectation value, it never samples bitstrings.
        final_circuit = self._build_circuit(
            self._state_prep, optimal_params, self._n, p
        )
        decision_qubits = self.problem.num_decision_qubits
        final_circuit.ensure_clbits(decision_qubits)
        final_circuit.measure_all(
            qubits=range(decision_qubits), clbits=range(decision_qubits)
        )
        counts = self.runner.execute(final_circuit, shots=num_shots)

        best_bitstring = min(
            counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        best_cost = self.problem.cost(self.problem.decode(best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {best_bitstring}  |  Energy: {best_cost:.4f}")
            print(f"  Optimizer calls: {len(histories['energy_history'])}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            final_best_bitstring=best_bitstring,
            final_best_cost=best_cost,
            final_counts=counts,
            final_params=optimal_params,
            histories=histories,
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
        """
        Public helper: build the VQE circuit for given parameters.

        Args:
            theta:      parameters passed to the ansatz.
            p:          number of ansatz layers.
            state_prep: state preparation callable. Defaults to problem.get_state_preparation.

        Returns:
            The QCircuit.
        """
        if state_prep is None:
            state_prep = self.problem.get_state_preparation
        return self._build_circuit(state_prep, theta, self.problem.num_qubits, p)
