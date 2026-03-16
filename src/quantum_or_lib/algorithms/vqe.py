"""
quantum_or_lib/algorithms/vqe.py

Variational Quantum Eigensolver (VQE).

Minimises the expectation value ⟨ψ(θ)|H|ψ(θ)⟩ over a parameterised ansatz
circuit ψ(θ) using a classical optimizer. The ground state energy corresponds
to the optimal solution cost.

The problem must implement VQEMixin.

Reference: Peruzzo et al. (2014) — "A variational eigenvalue solver on a
photonic chip"

Usage:

    from quantum_or_lib.algorithms.vqe import VQE
    from quantum_or_lib.ansatz.ry_brickwork import ry_brickwork_ansatz
    from scipy.optimize import minimize

    algorithm = VQE(
        problem=my_problem,
        runner=my_runner,
        ansatz=ry_brickwork_ansatz,
        optimizer=lambda f, x0: minimize(f, x0, method='COBYLA'),
    )
    result = algorithm.run(p=3, num_shots=1024, verbose=True)
"""

import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.mixins.vqe import VQEMixin


class VQE(BaseAlgorithm):
    """
    VQE with injectable ansatz and classical optimizer.

    The ansatz callable must have signature:
        ansatz(qc: QCircuit, theta: np.ndarray, num_qubits: int, p: int) -> None
    """

    def __init__(self, problem, runner, ansatz, optimizer):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing VQEMixin.
            runner:    runner providing execute(circuit, shots) -> counts
                       and expectation_value(circuit, hamiltonian) -> float.
            ansatz:    callable(qc, theta, num_qubits, p) -> None.
                       Applies the parameterised ansatz in place.
            optimizer: callable(objective_fn, initial_params) -> result.
                       result.x must contain the optimal parameters.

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
        self.optimizer = optimizer

    def run(
        self,
        p: int = 1,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        state_prep=None,
        maxiter: int = None,
        verbose: bool = False,
    ) -> OptimizationResult:
        """
        Runs VQE optimisation.

        Args:
            p:              number of ansatz layers.
            num_shots:      number of measurement shots for final sampling.
            initial_params: initial theta values, shape (num_qubits * p,).
                            If None, uses problem.get_ansatz_parameters()
                            or falls back to random uniform in [0, 2π].
            state_prep:     optional callable returning a state preparation
                            QCircuit. Defaults to problem.get_state_preparation().
            maxiter:        maximum number of optimizer calls. If provided,
                            passed to the optimizer and used for the progress bar.
                            If None, the optimizer runs until convergence.
            verbose:        if True, prints energy and parameters at each
                            optimizer call.
                            if False, only the progress bar is shown.

        Returns:
            OptimizationResult with:
                best_bitstring:  most frequently measured bitstring at optimum.
                best_cost:       ground state energy estimate at optimal params.
                counts:          measurement counts at optimal parameters.
                energy_history:  expectation value at each optimizer call.
                optimal_params:  final theta array, shape (num_qubits * p,).

        Raises:
            ValueError: if p <= 0, num_shots <= 0, or maxiter <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if maxiter is not None and maxiter <= 0:
            raise ValueError(f"maxiter must be positive, got {maxiter}.")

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
        maxiter_str = str(maxiter) if maxiter is not None else "until convergence"
        print(
            f"Qubits: {n}  |  Layers: {p}  |  Params: {n * p}  |  Shots: {num_shots}  |  Max calls: {maxiter_str}"
        )

        pbar = tqdm(
            total=maxiter,
            desc="  Optimising",
            unit="call",
            bar_format="{l_bar}{bar}| {n}/{total} calls [{elapsed}<{remaining}, {rate_fmt}]"
            if maxiter
            else "{l_bar}{bar}| {n} calls [{elapsed}, {rate_fmt}]",
        )

        def objective(theta):
            circuit = self._build_circuit(state_prep, theta, n, p)
            energy = self.runner.expectation_value(circuit, hamiltonian)
            energy_history.append(float(energy))

            pbar.set_postfix(energy=f"{energy:.4f}")

            if verbose:
                tqdm.write(
                    f"  [Call {len(energy_history):4d}]  "
                    f"energy={energy:.6f}  "
                    f"theta={np.round(theta, 3)}"
                )

            pbar.update(1)
            return energy

        opt_result = self.optimizer(objective, initial_params, maxiter=maxiter)
        optimal_params = opt_result.x
        pbar.close()

        # Final sampling at optimal parameters
        final_circuit = self._build_circuit(state_prep, optimal_params, n, p)
        counts = self.runner.execute(final_circuit, num_shots)
        best_bitstring = max(counts, key=counts.get)
        best_cost = energy_history[-1] if energy_history else float("inf")

        print(f"\n{'─' * 50}")
        print(f"  Best: {best_bitstring}  |  Energy: {best_cost:.4f}")
        print(f"  Optimizer calls: {len(energy_history)}")
        print(f"{'─' * 50}\n")

        return OptimizationResult(
            best_bitstring=best_bitstring,
            best_cost=best_cost,
            counts=counts,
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
