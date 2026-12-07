"""
quantum_or_lib/algorithms/fvqe.py
"""

from collections.abc import Callable

import numpy as np
from tqdm import tqdm

from quantum_or_lib.algorithms._base import VariationalAlgorithm
from quantum_or_lib.algorithms._result import EvalResult, OptimizationResult
from quantum_or_lib.algorithms.optimizers.f_natural_gradient import (
    FilteredNaturalGradient,
)
from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import (
    ParameterShift,
)
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.fvqe import FVQEMixin
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.runners._base import Counts


class FVQE(VariationalAlgorithm):
    """
    FVQE with parameter shift rule gradients and natural gradient learning rate.
    """

    def __init__(self, problem, runner, optimizer=None):
        """
        Args:
            problem:   problem implementing FVQEMixin.
            runner:    runner used to execute circuits.
            optimizer: parameter optimizer. Defaults to FilteredNaturalGradient
                       with parameter-shift gradients.

        Raises:
            TypeError: if the problem does not implement FVQEMixin.
        """
        if not isinstance(problem, FVQEMixin):
            raise TypeError(
                f"FVQE requires the problem to implement FVQEMixin. "
                f"Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.optimizer = optimizer or FilteredNaturalGradient(ParameterShift())
        # Set per-run by run(), read by evaluate().
        self._compiled_circuit = None
        self._param_names = None
        self._num_shots = None
        self._tau = None

    def _evaluate(self, thetas: np.ndarray) -> list[EvalResult]:
        """
        Execute the compiled circuit at every row of thetas, in one
        execute_compiled call, and compute FVQE quantities per point.

        The outcomes of all the points are costed together, in one
        problem.costs_from_bits call on their bits (Counts.bits).

        Returns:
            Per point, an EvalResult with the average cost, the best sampled
            cost, the counts and extra["filtered_F"] = mean of cost^(-tau)
            over the shots (the filtered objective used by
            FilteredNaturalGradient).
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
        """EvalResult of one point from its counts and the cost of each outcome (in key order)."""
        occ = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
        return EvalResult(
            cost=_mean_cost(occ, costs, self._num_shots),
            best_cost=costs.min(),
            counts=counts,
            extra={"filtered_F": _filtered_F(occ, costs, self._tau, self._num_shots)},
        )

    def run(
        self,
        p: int = 1,
        max_eval: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        tau: int | None = None,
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
        Optimise the ansatz parameters with the filtering VQE loop.

        Args:
            p:              number of ansatz layers.
            max_eval:       maximum number of optimizer iterations.
            num_shots:      shots per circuit execution.
            initial_params: starting parameters. Defaults to problem.get_initial_params(p).
            tau:            filter order. Defaults to problem.get_filter_order().
            ansatz:         ansatz callable(qc, theta, n, p). Defaults to problem.get_ansatz().
            state_prep:     state preparation callable(problem) -> QCircuit.
                            Defaults to the problem's get_fvqe_state_preparation.
            optimizer:      optimizer overriding the one given at construction.
            output_level:   console verbosity.
            tol:            plateau tolerance for early stopping (None disables it).
            patience:       window size (iterations) for the plateau check.
            min_iterations: iterations to run before early stopping may trigger.
            plateau:        what the plateau check watches: "energy" (default,
                            the mean sampled cost stops moving) or "best" (the
                            best cost found stops improving).

        Returns:
            OptimizationResult with the best bitstring/cost, final counts, final
            params and per-iteration histories. extra["stop_reason"] is
            "plateau" if the plateau check stopped the loop, else "max_eval";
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

        self._tau = tau if tau is not None else self.problem.get_filter_order()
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
            print(f"\n[FVQE — {self.problem.name}]")
        if show_verbose:
            print(
                f"Qubits: {n}  |  Layers: {p}  |  Params: {num_params}"
                f"  |  tau: {self._tau}  |  Iterations: {max_eval}"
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
            extra_log=lambda result: tqdm.write(
                f"    F={result.extra['filtered_F']:.6f}"
            ),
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
            print(f"  Final avg cost: {histories['energy_history'][-1]:.4f}")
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
        Public helper: build the FVQE circuit for given parameters.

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


def _filtered_F(occ: np.ndarray, costs: np.ndarray, tau: int, shots: int) -> float:
    """Mean of cost^(-tau) over the shots."""
    # c ** -tau with Python floats (C pow), as the former loop did on numpy
    # scalars; numpy's array power may round differently.
    powered = np.array([c ** (-tau) for c in costs.tolist()])
    return np.cumsum(occ * powered)[-1] / shots
