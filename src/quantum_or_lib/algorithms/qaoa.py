"""
quantum_or_lib/algorithms/qaoa.py

Quantum Approximate Optimisation Algorithm (QAOA).

Reference: Farhi et al. (2014) — "A Quantum Approximate Optimization Algorithm"

Usage:

    from quantum_or_lib.algorithms.qaoa import QAOA
    from scipy.optimize import minimize

    algorithm = QAOA(
        problem=my_problem,
        runner=my_runner,
        optimizer=lambda f, x0, maxiter=None: minimize(
            f, x0, method='COBYLA',
            options={'maxiter': maxiter} if maxiter else {}
        ),
    )
    result = algorithm.run(p=3, num_shots=1024)

    # Override state_prep for a specific run (e.g. warm start benchmarking):
    result = algorithm.run(p=3, state_prep=warm_start)
"""

import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter


class QAOA(BaseAlgorithm):
    """
    QAOA with injectable classical optimizer and configurable state preparation.
    """

    def __init__(self, problem, runner, optimizer):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing QAOAMixin.
            runner:    runner providing compile(), execute_compiled(), expectation_value_compiled().
            optimizer: callable(objective_fn, initial_params, maxiter=None) -> result.
                       result.x must contain the optimal parameters.

        Raises:
            TypeError: if problem does not implement QAOAMixin.
        """
        if not isinstance(problem, QAOAMixin):
            raise TypeError(
                f"QAOA requires the problem to implement QAOAMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.optimizer = optimizer

    def run(
        self,
        p: int = 1,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        state_prep: callable = None,
        num_iterations: int = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Runs QAOA for p layers.

        Args:
            p:              number of QAOA layers.
            num_shots:      number of shots for final sampling.
            initial_params: initial gamma and beta, shape (2*p,).
                            Defaults to random uniform in [0, 2π].
            state_prep:     callable() -> QCircuit.
                            Defaults to problem.get_state_preparation.
            num_iterations: maximum optimizer calls (also controls progress bar).
            output_level:   OutputLevel.SILENT  — no output (benchmarks).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + energy per call.
                            OutputLevel.DEBUG   — verbose + gamma, beta, Hamiltonian.

        Returns:
            OptimizationResult with best_bitstring, best_cost, counts,
            energy_history, optimal_params.

        Raises:
            ValueError: if p, num_shots, or num_iterations are not positive.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if num_iterations is not None and num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}.")

        # Resolve run-level overrides vs problem defaults
        state_prep = (
            state_prep
            if state_prep is not None
            else type(self.problem).get_qaoa_state_preparation
        )
        if initial_params is None:
            initial_params = np.random.uniform(0, 2 * np.pi, 2 * p)

        show_silent = output_level == OutputLevel.SILENT
        show_verbose = output_level in (OutputLevel.VERBOSE, OutputLevel.DEBUG)
        show_debug = output_level == OutputLevel.DEBUG

        hamiltonian = self.problem.get_cost_hamiltonian()
        mixer = self.problem.get_mixer_hamiltonian()
        energy_history = []

        if not show_silent:
            print(f"\n[QAOA — {self.problem.name}]")
        if show_verbose:
            num_iter_str = (
                str(num_iterations)
                if num_iterations is not None
                else "until convergence"
            )
            print(
                f"Layers: {p}  |  Params: {2 * p}  |  Shots: {num_shots}  |  Max calls: {num_iter_str}"
            )
        if show_debug:
            print(f"\n  Hamiltonian terms : {len(hamiltonian)}")
            print(f"  Mixer terms       : {len(mixer)}")
            print(f"  Qubits            : {self.problem.num_qubits}")
            print(f"  Decision qubits   : {self.problem.num_decision_qubits}")
            print(
                f"  Initial params    : gamma={np.round(initial_params[:p], 3)}  beta={np.round(initial_params[p:], 3)}"
            )
            print("\n  Hamiltonian (top 10 by |coeff|):")
            for coeff, pauli in sorted(
                hamiltonian, key=lambda x: abs(x[0]), reverse=True
            )[:10]:
                print(f"    {coeff:+.4f}  {pauli}")
            print("\n  Mixer:")
            for coeff, pauli in mixer:
                print(f"    {coeff:+.4f}  {pauli}")

        # Build and compile symbolic circuit once (without measurements for expectation value)
        symbolic_circuit = self._build_circuit(state_prep, p, with_measurements=False)
        compiled = self.runner.compile(symbolic_circuit)

        def param_bindings(params: np.ndarray) -> dict:
            return {f"gamma_{i}": float(params[i]) for i in range(p)} | {
                f"beta_{i}": float(params[p + i]) for i in range(p)
            }

        pbar = tqdm(
            total=num_iterations,
            desc="  Optimising",
            unit="call",
            disable=show_silent,
            bar_format="{l_bar}{bar}| {n}/{total} calls [{elapsed}<{remaining}, {rate_fmt}]"
            if num_iterations
            else "{l_bar}{bar}| {n} calls [{elapsed}, {rate_fmt}]",
        )

        def objective(params):
            energy = self.runner.expectation_value_compiled(
                compiled, param_bindings(params), hamiltonian
            )
            energy_history.append(float(energy))
            pbar.set_postfix(energy=f"{energy:.4f}")
            pbar.update(1)

            if show_verbose:
                tqdm.write(f"  [Call {len(energy_history):4d}]  energy={energy:.6f}")
            if show_debug:
                tqdm.write(
                    f"    gamma={np.round(params[:p], 3)}  beta={np.round(params[p:], 3)}"
                )

            return energy

        opt_result = self.optimizer(objective, initial_params, maxiter=num_iterations)
        optimal_params = opt_result.x
        pbar.close()

        # Final sampling with measurements
        final_circuit = self._build_circuit(state_prep, p, with_measurements=True)
        final_compiled = self.runner.compile(final_circuit)
        counts = self.runner.execute_compiled(
            final_compiled, param_bindings(optimal_params), shots=num_shots
        )

        best_bitstring = min(
            counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        best_cost = self.problem.cost(self.problem.decode(best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {best_bitstring}  |  Cost: {best_cost:.4f}")
            print(f"  Optimizer calls: {len(energy_history)}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            best_bitstring=best_bitstring,
            best_cost=best_cost,
            counts=counts,
            energy_history=energy_history,
            optimal_params=optimal_params,
        )

    def _build_circuit(
        self, state_prep: callable, p: int, with_measurements: bool
    ) -> QCircuit:
        """
        Builds a symbolic QAOA circuit.

        Args:
            state_prep:        callable() -> QCircuit.
            p:                 number of QAOA layers.
            with_measurements: if True, appends measurements on decision qubits.

        Returns:
            Symbolic QCircuit with Parameter objects as gate angles.
        """
        qc = state_prep(self.problem)
        hamiltonian = self.problem.get_cost_hamiltonian()
        mixer = self.problem.get_mixer_hamiltonian()

        for layer in range(p):
            self._apply_cost_unitary(qc, hamiltonian, Parameter(f"gamma_{layer}"))
            self._apply_mixer_unitary(qc, mixer, Parameter(f"beta_{layer}"))

        if with_measurements:
            n = self.problem.num_decision_qubits
            for q in range(n):
                qc.measure(q, q)

        return qc

    def _apply_cost_unitary(self, qc: QCircuit, hamiltonian: list, gamma: Parameter):
        from quantum_or_lib.primitives.phase import z_i

        for coeff, pauli_str in hamiltonian:
            z_qubits = [i for i, p in enumerate(pauli_str) if p == "Z"]
            if 1 <= len(z_qubits) <= 3:
                z_i(qc, coeff, gamma, 1.0, *z_qubits)

    def _apply_mixer_unitary(self, qc: QCircuit, mixer: list, beta: Parameter):
        for coeff, pauli_str in mixer:
            for q in [i for i, p in enumerate(pauli_str) if p == "X"]:
                qc.rx(beta * (2.0 * coeff), q)

    def build_circuit(
        self,
        p: int,
        state_prep: callable = None,
    ) -> QCircuit:
        """
        Public helper: builds a concrete QAOA circuit from a flat params array.

        Args:
            p:          number of layers.
            state_prep: optional override for state preparation.

        Returns:
            QCircuit with measurements, ready for execution or drawing.
        """
        state_prep = (
            state_prep
            if state_prep is not None
            else type(self.problem).get_qaoa_state_preparation
        )
        return self._build_circuit(state_prep, p, with_measurements=True)
