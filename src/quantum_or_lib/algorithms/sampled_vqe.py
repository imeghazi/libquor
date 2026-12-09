"""
quantum_or_lib/algorithms/sampled_vqe.py

Sampling-based VQE, the base of FVQE and CVaRVQE.

The energy at theta is the mean cost of the sampled outcomes: the
expectation <psi(theta)|H|psi(theta)> of the diagonal cost Hamiltonian,
estimated from num_shots shots. Costs are computed classically from the
decoded bitstrings, so any problem implementing FVQEMixin (encoding,
ansatz, state preparation, initial parameters) works unchanged.

The optimizer is a parameter: any BaseOptimizer, e.g.

    from quantum_or_lib.algorithms import SampledVQE
    from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    SampledVQE(problem, runner, GradientDescent(ParameterShift(), lr=0.1))
    SampledVQE(problem, runner, ScipyOptimizer(method="COBYLA", relative_tol=True))

    result = algorithm.run(p=1, max_eval=500, num_shots=200)

Every evaluation of several points (the 2 x n_params shifted points of a
parameter-shift gradient) is sampled in one runner.execute_compiled call
and costed in one problem.costs_from_bits call.

Subclasses change the objective of a point (_result) and their default
optimizer (_default_optimizer):
    FVQE     filtered objective, filtered natural gradient (Amaro et al. 2022)
    CVaRVQE  CVaR of the sampled costs, COBYLA (Barkoutsos et al. 2020)

VQE (vqe.py) is the expectation-value variant, on a Hamiltonian and an
ansatz of its own.
"""

from collections.abc import Callable

import numpy as np
from tqdm import tqdm

from quantum_or_lib.algorithms._base import VariationalAlgorithm
from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.runners._base import Counts


class SampledVQE(VariationalAlgorithm):
    """
    VQE minimising the mean sampled cost with an injectable optimizer.
    """

    def __init__(self, problem, runner, optimizer=None):
        """
        Args:
            problem:   problem implementing FVQEMixin.
            runner:    runner used to execute circuits.
            optimizer: parameter optimizer (BaseOptimizer). Defaults to
                       _default_optimizer() (here: gradient descent with
                       parameter-shift gradients, lr = 0.1).

        Raises:
            TypeError: if the problem does not implement FVQEMixin.
        """
        if not isinstance(problem, FVQEMixin):
            raise TypeError(
                f"{type(self).__name__} requires the problem to implement FVQEMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.optimizer = optimizer or self._default_optimizer()
        # Set per-run by run(), read by evaluate().
        self._compiled_circuit = None
        self._param_names = None
        self._num_shots = None

    def _default_optimizer(self):
        """Optimizer used when none is given."""
        return GradientDescent(ParameterShift(), lr=0.1)

    def _evaluate(self, thetas: np.ndarray) -> list[EvalResult]:
        """
        Execute the compiled circuit at every row of thetas, in one
        execute_compiled call, and compute the objective of each point.

        The outcomes of all the points are costed together, in one
        problem.costs_from_bits call on their bits (Counts.bits).

        Returns:
            Per point, the EvalResult of _result.
        """
        params = [dict(zip(self._param_names, theta.tolist())) for theta in thetas]
        counts_list = self.runner.execute_compiled(self._compiled_circuit, params, self._num_shots)
        costs = np.asarray(
            self.problem.costs_from_bits(np.concatenate([c.bits for c in counts_list])),
            dtype=float,
        )
        ends = np.cumsum([len(c) for c in counts_list])
        return [
            self._result(counts, costs[end - len(counts) : end])
            for counts, end in zip(counts_list, ends)
        ]

    def _result(self, counts: Counts, costs: np.ndarray) -> EvalResult:
        """
        EvalResult of one point from its counts and the cost of each outcome
        (in key order): cost = the mean sampled cost, the best sampled cost,
        the counts.
        """
        return EvalResult(
            cost=_mean_cost(counts.occ, costs, self._num_shots),
            best_cost=costs.min(),
            counts=counts,
        )

    def _log_line(self, result: EvalResult) -> str:
        """Verbose line printed after each iteration."""
        return f"    E={result.cost:.6f}"

    def _describe(self) -> str:
        """Run settings printed in verbose mode, besides qubits, layers, params and iterations."""
        return ""

    def run(
        self,
        p: int = 1,
        max_eval: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        ansatz: Callable | None = None,
        state_prep: Callable | None = None,
        optimizer=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        tol: float | None = None,
        patience: int = 10,
        min_iterations: int = 0,
        plateau: str = "energy",
    ) -> OptimizationResult:
        """
        Optimise the ansatz parameters.

        Args:
            p:              number of ansatz layers.
            max_eval:       maximum number of optimizer iterations.
            num_shots:      shots per circuit execution.
            initial_params: starting parameters. Defaults to problem.get_initial_params(p).
            ansatz:         ansatz callable(qc, theta, n, p). Defaults to problem.get_ansatz().
            state_prep:     state preparation callable(problem) -> QCircuit.
                            Defaults to the problem's get_fvqe_state_preparation.
            optimizer:      optimizer overriding the one given at construction.
            output_level:   console verbosity.
            tol:            plateau tolerance for early stopping (None disables it).
            patience:       window size (iterations) for the plateau check.
            min_iterations: iterations to run before early stopping may trigger.
            plateau:        what the plateau check watches: "energy" (default,
                            the objective stops moving) or "best" (the best
                            cost found stops improving).

        Returns:
            OptimizationResult with the best bitstring/cost, final counts, final
            params and per-iteration histories (energy_history: the objective
            of each iteration). extra["stop_reason"] is "plateau" if the
            plateau check stopped the loop, else "max_eval";
            extra["n_samples"] (= extra["n_cost_evals"]) is num_shots times
            the number of batches sampled, the final evaluation included.

        Raises:
            ValueError: if p, max_eval or num_shots is not positive.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if max_eval <= 0:
            raise ValueError(f"max_eval must be positive, got {max_eval}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        optimizer = optimizer or self.optimizer

        self._num_shots = num_shots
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

        if not show_silent:
            print(f"\n[{type(self).__name__} — {self.problem.name}]")
        if show_verbose:
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {num_params}"
                f"{self._describe()}  |  Iterations: {max_eval}"
            )
            print(f"Initial parameters: {theta}")

        self._param_names = [f"th_{i}" for i in range(num_params)]
        parameters = [Parameter(name) for name in self._param_names]
        symbolic_circuit = self._build_circuit(state_prep, parameters, n, p, ansatz)
        self._compiled_circuit = self.runner.compile(symbolic_circuit)

        if show_debug:
            if self.runner.__class__.__name__ == "AerRunner":
                print(self._compiled_circuit.native)
            else:
                raise TypeError(
                    f"print not supported with {self.runner.__class__.__name__}"
                    "\nTry with AerRunner."
                )

        pbar = tqdm(total=max_eval, desc="  Optimising", disable=show_silent)

        final_params, histories = self._optimize(
            optimizer,
            theta,
            max_eval,
            tol,
            patience,
            min_iterations,
            pbar,
            show_verbose,
            show_debug,
            extra_log=lambda result: tqdm.write(self._log_line(result)),
            plateau=plateau,
        )
        pbar.close()

        final = self.evaluate(final_params)
        n_samples = num_shots * (sum(histories["n_circuit_executions_history"]) + 1)
        final_best_bitstring = min(
            final.counts, key=lambda b: self.problem.cost(self.problem.decode(b))
        )
        final_best_cost = self.problem.cost(self.problem.decode(final_best_bitstring))

        if not show_silent:
            print(f"\n{'─' * 50}")
            print(f"  Best: {final_best_bitstring}  |  Cost: {final_best_cost:.4f}")
            print(f"  Final objective: {histories['energy_history'][-1]:.4f}")
            print(f"{'─' * 50}\n")

        return OptimizationResult(
            final_best_bitstring=final_best_bitstring,
            final_best_cost=final_best_cost,
            final_counts=final.counts,
            final_params=final_params,
            histories=histories,
            extra={
                "stop_reason": (
                    "plateau"
                    if len(histories["energy_history"]) < max_eval
                    else "max_eval"
                ),
                # Every batch sampled, the final evaluation included; each
                # shot counts as one cost evaluation.
                "n_samples": n_samples,
                "n_cost_evals": n_samples,
            },
        )

    def _build_circuit(self, state_prep, theta, n, p, ansatz) -> QCircuit:
        """
        Assemble state preparation + ansatz and measure the decision qubits.

        Args:
            state_prep: callable(problem) -> QCircuit.
            theta:      parameters (symbolic or numeric) passed to the ansatz.
            n:          number of qubits the ansatz acts on.
            p:          number of ansatz layers.
            ansatz:     callable(qc, theta, n, p), applied in place.

        Returns:
            The measured QCircuit.
        """
        qc = state_prep(self.problem)
        ansatz(qc, theta, n, p)
        decision_qubits = self.problem.num_decision_qubits
        qc.ensure_clbits(decision_qubits)
        qc.measure_all(qubits=range(decision_qubits), clbits=range(decision_qubits))
        return qc

    def build_circuit(self, theta, p, ansatz=None, state_prep=None) -> QCircuit:
        """
        Public helper: build the circuit for given parameters.

        Args:
            theta:      parameters passed to the ansatz.
            p:          number of ansatz layers.
            ansatz:     ansatz callable. Defaults to problem.get_ansatz().
            state_prep: state preparation callable. Defaults to the problem's
                        get_fvqe_state_preparation.

        Returns:
            The measured QCircuit.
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


# The sums add the terms one by one in the order of the outcomes (np.cumsum
# is sequential), as the former per-bitstring loop over the counts did, so
# the values are the same floats.


def _mean_cost(occ: np.ndarray, costs: np.ndarray, shots: int) -> float:
    """Mean sampled cost: sum of (occurrences / shots) x cost."""
    return np.cumsum((occ / shots) * costs)[-1]
