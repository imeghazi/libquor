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
        optimizer=lambda f, x0, max_eval=None: minimize(
            f, x0, method='COBYLA',
            options={'max_eval': max_eval} if max_eval else {}
        ),
    )
    result = algorithm.run(p=3, num_shots=1024)

    # Override state_prep for a specific run (e.g. warm start benchmarking):
    result = algorithm.run(p=3, state_prep=warm_start)
"""

from collections.abc import Callable

import numpy as np
from tqdm import tqdm

from quantum_or_lib.algorithms._base import VariationalAlgorithm
from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.primitives.pauli_evolution import (
    first_noncommuting_pair,
    is_diagonal,
    pauli_evolution,
    validate_pauli_terms,
)


class QAOA(VariationalAlgorithm):
    """
    QAOA with injectable classical optimizer and configurable state preparation.
    """

    def __init__(self, problem, runner, optimizer=None):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing QAOAMixin.
            runner:    runner providing compile(), execute_compiled(), expectation_value_compiled().
            optimizer: BaseOptimizer instance. Defaults to ScipyOptimizer(method="COBYLA").

        Raises:
            TypeError: if problem does not implement QAOAMixin.
        """
        if not isinstance(problem, QAOAMixin):
            raise TypeError(
                f"QAOA requires the problem to implement QAOAMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.optimizer = optimizer or ScipyOptimizer(method="COBYLA")

        # Run-scoped state, set by run() and read by evaluate(). Safe since
        # runs on a given instance are always sequential.
        self._compiled_circuit = None
        self._p = None
        self._hamiltonian = None

    def _evaluate(self, thetas: np.ndarray) -> list[EvalResult]:
        """
        Evaluates the QAOA cost expectation value at every row of `thetas`,
        one point after the other. No sampling happens mid-optimization, so
        `best_cost`/`counts` are left unset — only the final call after
        optimization samples bitstrings.
        """
        return [
            EvalResult(
                cost=float(
                    self.runner.expectation_value_compiled(
                        self._compiled_circuit, self._param_bindings(theta), self._hamiltonian
                    )
                )
            )
            for theta in thetas
        ]

    def _param_bindings(self, theta: np.ndarray) -> dict:
        """Map a flat theta = [gammas..., betas...] to {'gamma_i': ..., 'beta_i': ...}."""
        p = self._p
        return {f"gamma_{i}": float(theta[i]) for i in range(p)} | {
            f"beta_{i}": float(theta[p + i]) for i in range(p)
        }

    def run(
        self,
        p: int = 1,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        state_prep: Callable | None = None,
        max_eval: int | None = None,
        optimizer=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
    ) -> OptimizationResult:
        """
        Runs QAOA for p layers.

        Args:
            p:              number of QAOA layers.
            num_shots:      number of shots for final sampling.
            initial_params: initial gamma and beta, shape (2*p,).
                            Defaults to random uniform in [0, 2π].
            state_prep:     Callable() -> QCircuit.
                            Defaults to problem.get_state_preparation.
            max_eval:       budget on the total number of optimizer update
                            steps. Used for progress bar when set.
            optimizer:      BaseOptimizer instance.
                            Defaults to the instance's optimizer.
            output_level:   OutputLevel.SILENT  — no output (experiments).
                            OutputLevel.COMPACT — progress bar only (default).
                            OutputLevel.VERBOSE — progress bar + energy per call.
                            OutputLevel.DEBUG   — verbose + gamma, beta, Hamiltonian.
            tol:            plateau-detection threshold on the cost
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
            ValueError: if p, num_shots, or max_eval are not positive.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")
        if max_eval is not None and max_eval <= 0:
            raise ValueError(f"max_eval must be positive, got {max_eval}.")

        optimizer = optimizer or self.optimizer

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

        self._p = p
        self._hamiltonian = self.problem.get_cost_hamiltonian()
        mixer = self.problem.get_mixer_hamiltonian()

        if not show_silent:
            print(f"\n[QAOA — {self.problem.name}]")
        if show_verbose:
            num_iter_str = (
                str(max_eval) if max_eval is not None else "until convergence"
            )
            print(
                f"Layers: {p}  |  Params: {2 * p}  |  Shots: {num_shots}  |  Max calls: {num_iter_str}"
            )
        if show_debug:
            print(f"\n  Hamiltonian terms : {len(self._hamiltonian)}")
            print(f"  Mixer terms       : {len(mixer)}")
            print(f"  Qubits            : {self.problem.num_qubits}")
            print(f"  Decision qubits   : {self.problem.num_decision_qubits}")
            print(
                f"  Initial params    : gamma={np.round(initial_params[:p], 3)}  beta={np.round(initial_params[p:], 3)}"
            )
            print("\n  Hamiltonian (top 10 by |coeff|):")
            for coeff, pauli in sorted(
                self._hamiltonian, key=lambda x: abs(x[0]), reverse=True
            )[:10]:
                print(f"    {coeff:+.4f}  {pauli}")
            print("\n  Mixer:")
            for coeff, pauli in mixer:
                print(f"    {coeff:+.4f}  {pauli}")

        self._check_hamiltonians(self._hamiltonian, mixer, show_silent, show_debug)

        # Build and compile symbolic circuit once (without measurements for expectation value)
        symbolic_circuit = self._build_circuit(state_prep, p, with_measurements=False)
        self._compiled_circuit = self.runner.compile(symbolic_circuit)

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
            extra_log=lambda result: tqdm.write(f"    energy={result.cost:.6f}"),
        )
        pbar.close()

        # Final sampling with measurements
        final_circuit = self._build_circuit(state_prep, p, with_measurements=True)
        final_compiled = self.runner.compile(final_circuit)
        counts = self.runner.execute_compiled(
            final_compiled, self._param_bindings(optimal_params), shots=num_shots
        )

        best_bitstring = min(
            counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        best_cost = self.problem.cost(self.problem.decode(best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {best_bitstring}  |  Cost: {best_cost:.4f}")
            print(f"  Optimizer calls: {len(histories['energy_history'])}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            final_best_bitstring=best_bitstring,
            final_best_cost=best_cost,
            final_counts=counts,
            final_params=optimal_params,
            histories=histories,
        )

    def _build_circuit(
        self, state_prep: Callable, p: int, with_measurements: bool
    ) -> QCircuit:
        """
        Builds a symbolic QAOA circuit.

        Args:
            state_prep:        Callable() -> QCircuit.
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
            qc.ensure_clbits(n)
            qc.measure_all(qubits=range(n), clbits=range(n))

        return qc

    def _apply_cost_unitary(self, qc: QCircuit, hamiltonian: list, gamma: Parameter):
        """
        Append exp(-i gamma H_C) for a cost Hamiltonian made of any Pauli terms.

        Exact when the terms pairwise commute (always the case for a diagonal
        cost); otherwise one first-order Trotter step (run() warns).

        Args:
            qc:          circuit modified in place.
            hamiltonian: list of (coefficient, pauli_string).
            gamma:       cost angle (symbolic or numeric).
        """
        pauli_evolution(qc, hamiltonian, gamma)

    def _apply_mixer_unitary(self, qc: QCircuit, mixer: list, beta: Parameter):
        """
        Append exp(-i beta H_M) for a mixer made of any Pauli terms (X, XY, ...).

        Exact when the terms pairwise commute; otherwise the terms are applied
        in the given order (one Trotter step, the usual choice for XY mixers).

        Args:
            qc:    circuit modified in place.
            mixer: list of (coefficient, pauli_string).
            beta:  mixer angle (symbolic or numeric).
        """
        pauli_evolution(qc, mixer, beta)

    def _check_hamiltonians(
        self, hamiltonian: list, mixer: list, show_silent: bool, show_debug: bool
    ):
        """
        Validate the cost and mixer terms and report how they are rendered.

        Raises:
            ValueError: on a malformed term (see validate_pauli_terms).
        """
        n = self.problem.num_qubits
        validate_pauli_terms(hamiltonian, n, "Cost Hamiltonian")
        validate_pauli_terms(mixer, n, "Mixer Hamiltonian")

        cost_pair = first_noncommuting_pair(hamiltonian)
        if cost_pair is not None and not show_silent:
            print(
                f"  Warning: cost terms '{cost_pair[0]}' and '{cost_pair[1]}' do not "
                f"commute; exp(-i gamma H_C) is applied as one Trotter step."
            )
        if show_debug:
            mixer_pair = first_noncommuting_pair(mixer)
            print(f"  Cost diagonal     : {is_diagonal(hamiltonian)}")
            print(
                "  Mixer exact       : "
                + (
                    "yes"
                    if mixer_pair is None
                    else f"no (Trotter step, e.g. '{mixer_pair[0]}' vs '{mixer_pair[1]}')"
                )
            )

    def build_circuit(
        self,
        p: int,
        state_prep: Callable | None = None,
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
