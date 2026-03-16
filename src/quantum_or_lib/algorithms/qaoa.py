"""
quantum_or_lib/algorithms/qaoa.py

Quantum Approximate Optimisation Algorithm (QAOA).

Alternates between a cost unitary (from the problem Hamiltonian) and a
mixer unitary (from the mixer Hamiltonian) for p layers, with classically
optimised parameters gamma and beta.

The problem must implement QAOAMixin.

Reference: Farhi et al. (2014) — "A Quantum Approximate Optimization Algorithm"

Usage:

    from quantum_or_lib.algorithms.qaoa import QAOA
    from scipy.optimize import minimize

    algorithm = QAOA(
        problem=my_problem,
        runner=my_runner,
        optimizer=lambda f, x0: minimize(f, x0, method='COBYLA'),
    )
    result = algorithm.run(p=3, num_shots=1024, verbose=True)
"""

import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.mixins.qaoa import QAOAMixin


class QAOA(BaseAlgorithm):
    """
    QAOA with injectable classical optimizer and configurable state preparation.

    The optimizer callable must accept (objective_fn, initial_params) and
    return an object with a .x attribute holding the optimal parameters,
    matching scipy.optimize.minimize's return interface.
    """

    def __init__(self, problem, runner, optimizer):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing QAOAMixin.
            runner:    runner providing execute(circuit, shots) -> counts
                       and expectation_value(circuit, hamiltonian) -> float.
            optimizer: callable(objective_fn, initial_params) -> result.
                       result.x must contain the optimal parameters.

        Raises:
            TypeError: if problem does not implement QAOAMixin.
        """
        if not isinstance(problem, QAOAMixin):
            raise TypeError(
                f"QAOA requires the problem to implement QAOAMixin "
                f"(get_cost_hamiltonian). Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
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
        Runs QAOA for p layers.

        Args:
            p:              number of QAOA layers (depth).
            num_shots:      number of measurement shots for final sampling.
            initial_params: initial gamma and beta values, shape (2*p,).
                            If None, initialised uniformly in [0, 2π].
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
                best_cost:       expectation value at optimal parameters.
                counts:          measurement counts at optimal parameters.
                energy_history:  expectation value at each optimizer call.
                optimal_params:  optimal gamma and beta array, shape (2*p,).

        Raises:
            ValueError: if p <= 0, num_shots <= 0, or maxiter <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if maxiter is not None and maxiter <= 0:
            raise ValueError(f"maxiter must be positive, got {maxiter}.")

        if state_prep is None:
            state_prep = self.problem.get_state_preparation
        if initial_params is None:
            initial_params = np.random.uniform(0, 2 * np.pi, 2 * p)

        hamiltonian = self.problem.get_cost_hamiltonian()
        mixer = self.problem.get_mixer_hamiltonian()
        energy_history = []

        print(f"\n[QAOA — {self.problem.name}]")
        maxiter_str = str(maxiter) if maxiter is not None else "until convergence"
        print(
            f"Layers: {p}  |  Params: {2 * p}  |  Shots: {num_shots}  |  Max calls: {maxiter_str}"
        )

        pbar = tqdm(
            total=maxiter,
            desc="  Optimising",
            unit="call",
            bar_format="{l_bar}{bar}| {n}/{total} calls [{elapsed}<{remaining}, {rate_fmt}]"
            if maxiter
            else "{l_bar}{bar}| {n} calls [{elapsed}, {rate_fmt}]",
        )

        def objective(params):
            gamma = params[:p]
            beta = params[p:]
            circuit = self._build_qaoa_circuit(
                state_prep, gamma, beta, hamiltonian, mixer, p
            )
            energy = self.runner.expectation_value(circuit, hamiltonian)
            energy_history.append(float(energy))

            pbar.set_postfix(energy=f"{energy:.4f}")

            if verbose:
                tqdm.write(
                    f"  [Call {len(energy_history):4d}]  "
                    f"energy={energy:.6f}  "
                    f"gamma={np.round(gamma, 3)}  "
                    f"beta={np.round(beta, 3)}"
                )

            pbar.update(1)
            return energy

        opt_result = self.optimizer(objective, initial_params, maxiter=maxiter)
        optimal_params = opt_result.x
        pbar.close()

        # Final sampling at optimal parameters
        gamma = optimal_params[:p]
        beta = optimal_params[p:]
        final_circuit = self._build_qaoa_circuit(
            state_prep, gamma, beta, hamiltonian, mixer, p
        )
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

    def _build_qaoa_circuit(self, state_prep, gamma, beta, hamiltonian, mixer, p: int):
        """
        Builds the QAOA circuit for given gamma and beta parameters.

        Args:
            state_prep:  callable returning the initial state QCircuit.
            gamma:       cost unitary parameters, shape (p,).
            beta:        mixer unitary parameters, shape (p,).
            hamiltonian: cost Hamiltonian as list of (coeff, pauli_str).
            mixer:       mixer Hamiltonian as list of (coeff, pauli_str).
            p:           number of QAOA layers.

        Returns:
            QCircuit implementing the full QAOA ansatz.
        """
        qc = state_prep()
        for layer in range(p):
            self._apply_cost_unitary(qc, hamiltonian, gamma[layer])
            self._apply_mixer_unitary(qc, mixer, beta[layer])
        return qc

    def _apply_cost_unitary(self, qc, hamiltonian: list, gamma: float):
        """
        Applies the cost unitary exp(-i * gamma * H_cost) to the circuit.

        Args:
            qc:          QCircuit to append gates to.
            hamiltonian: list of (coeff, pauli_str) tuples.
            gamma:       rotation angle parameter.

        Returns:
            None. Modifies qc in place.
        """
        from quantum_or_lib.primitives.phase import z_i

        for coeff, pauli_str in hamiltonian:
            z_qubits = [i for i, p in enumerate(pauli_str) if p == "Z"]
            if len(z_qubits) == 1:
                z_i(qc, coeff, gamma, 1.0, z_qubits[0])
            elif len(z_qubits) == 2:
                z_i(qc, coeff, gamma, 1.0, z_qubits[0], z_qubits[1])
            elif len(z_qubits) == 3:
                z_i(qc, coeff, gamma, 1.0, z_qubits[0], z_qubits[1], z_qubits[2])

    def _apply_mixer_unitary(self, qc, mixer: list, beta: float):
        """
        Applies the mixer unitary exp(-i * beta * H_mixer) to the circuit.

        Args:
            qc:    QCircuit to append gates to.
            mixer: list of (coeff, pauli_str) tuples.
            beta:  rotation angle parameter.

        Returns:
            None. Modifies qc in place.
        """
        for coeff, pauli_str in mixer:
            x_qubits = [i for i, p in enumerate(pauli_str) if p == "X"]
            for q in x_qubits:
                qc.rx(2 * beta * coeff, q)
