"""
quantum_or_lib/algorithms/fvqe.py

Filtering Variational Quantum Eigensolver (FVQE).

Minimises a filtered cost expectation using the parameter shift rule as
the gradient estimator and a natural gradient learning rate derived from
the filter norm.

The filter weights each measurement outcome by cost(x)^(-tau), suppressing
high-cost states and amplifying low-cost ones. No Hamiltonian object required —
costs are computed classically from measurement outcomes via cost_fn.

Reference: Amaro et al. (2022) — "Filtering variational quantum algorithms
for combinatorial optimisation"

Usage:

    from quantum_or_lib.algorithms.fvqe import FVQE
    from quantum_or_lib.ansatz.ry_brickwork import ry_brickwork_ansatz

    algorithm = FVQE(
        problem=my_problem,
        runner=my_runner,
        ansatz=ry_brickwork_ansatz,
        cost_fn=lambda bits: my_cost(bits),
    )
    result = algorithm.run(p=3, num_iterations=100, num_shots=1024, verbose=True)
"""

import math
import numpy as np
from tqdm import tqdm
from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.mixins.fvqe import FVQEMixin


class FVQE(BaseAlgorithm):
    """
    FVQE with injectable ansatz and cost function.

    Uses the parameter shift rule to estimate gradients of the filtered
    cost expectation, with a natural gradient learning rate.

    The ansatz callable must have signature:
        ansatz(qc: QCircuit, theta: np.ndarray, num_qubits: int, p: int) -> None
    """

    def __init__(self, problem, runner, ansatz, cost_fn, decode_fn=None):
        """
        Args:
            problem:   QuantumOptimizationProblem implementing FVQEMixin.
            runner:    runner providing execute(circuit, shots) -> counts.
            ansatz:    callable(qc, theta, num_qubits, p) -> None.
                       Applies the parameterised ansatz in place.
            cost_fn:   callable(solution) -> float.
                       Returns the classical cost of a (decoded) solution.
            decode_fn: optional callable(bitstring: str) -> any.
                       Decodes a bitstring before passing to cost_fn.
                       If None, the raw bitstring is passed to cost_fn directly.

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
        self.cost_fn = cost_fn
        self.decode_fn = decode_fn if decode_fn is not None else (lambda x: x)

    def run(
        self,
        p: int = 1,
        num_iterations: int = 100,
        num_shots: int = 1024,
        initial_params: np.ndarray = None,
        tau: int = None,
        state_prep=None,
        verbose: bool = False,
    ) -> OptimizationResult:
        """
        Runs FVQE optimisation.

        At each iteration:
            1. Run the current circuit and compute average cost and filter F.
            2. For each theta_i, run two shifted circuits (±pi/2) to estimate
               the gradient via the parameter shift rule.
            3. Update theta using the natural gradient learning rate.

        Args:
            p:              number of ansatz layers.
            num_iterations: total number of gradient update steps.
            num_shots:      number of shots per circuit execution.
            initial_params: initial theta, shape (num_qubits * p,).
                            If None, uses problem hints or random uniform [0, 2π].
            tau:            filter exponent: cost(x)^(-tau) weights each state.
                            If None, uses problem.get_filter_order() (default 1).
            state_prep:     optional state preparation callable.
                            Defaults to problem.get_state_preparation().
            verbose:        if True, prints per-iteration details including
                            avg cost, filter value, and learning rate.
                            if False, only the progress bar is shown.

        Returns:
            OptimizationResult with:
                best_bitstring:  lowest-cost bitstring at final parameters.
                best_cost:       cost of best_bitstring.
                counts:          measurement counts at final parameters.
                energy_history:  average cost recorded at each iteration.
                optimal_params:  final theta array, shape (num_qubits * p,).

        Raises:
            ValueError: if p <= 0, num_iterations <= 0, or num_shots <= 0.
        """
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}.")
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}.")
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        if tau is None:
            tau = self.problem.get_filter_order()
        if state_prep is None:
            state_prep = self.problem.get_state_preparation

        n = self.problem.num_qubits

        if initial_params is None:
            hints = self.problem.get_ansatz_parameters()
            theta = hints.get("initial_params", np.random.uniform(0, 2 * np.pi, n * p))
        else:
            theta = np.copy(initial_params)

        energy_history = []

        print(f"\n[FVQE — {self.problem.name}]")
        print(f"Qubits: {n}  |  Layers: {p}  |  Params: {len(theta)}  |  tau: {tau}")

        with tqdm(
            total=num_iterations,
            desc="  Optimising",
            unit="iter",
            bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}]",
        ) as pbar:
            for iteration in range(num_iterations):
                prev_theta = np.copy(theta)

                # ----------------------------------------------------------
                # Step 1: run current circuit, compute avg cost and filter F
                # ----------------------------------------------------------
                qc = self._build_circuit(state_prep, prev_theta, n, p)
                counts = self.runner.execute(qc, num_shots)

                avg_cost = 0.0
                filtered_F = 0.0
                for bitstring, occur in counts.items():
                    prob = occur / num_shots
                    cost = self.cost_fn(self.decode_fn(bitstring))
                    avg_cost += prob * cost
                    filtered_F += occur * (cost ** (-tau))
                filtered_F /= num_shots

                energy_history.append(avg_cost)
                denom = 4 * math.sqrt(filtered_F**2)

                if denom == 0:
                    pbar.set_postfix(status="zero denominator — skipping")
                    pbar.update(1)
                    continue

                lr = denom / filtered_F

                # ----------------------------------------------------------
                # Step 2: parameter shift gradient for each theta_i
                # ----------------------------------------------------------
                for i in range(len(theta)):
                    prev_theta[i] += math.pi / 2
                    qc_plus = self._build_circuit(state_prep, prev_theta, n, p)
                    counts_plus = self.runner.execute(qc_plus, num_shots)
                    F_plus = (
                        sum(
                            occur * (self.cost_fn(self.decode_fn(b)) ** (-tau))
                            for b, occur in counts_plus.items()
                        )
                        / num_shots
                    )
                    prev_theta[i] -= math.pi / 2

                    prev_theta[i] -= math.pi / 2
                    qc_minus = self._build_circuit(state_prep, prev_theta, n, p)
                    counts_minus = self.runner.execute(qc_minus, num_shots)
                    F_minus = (
                        sum(
                            occur * (self.cost_fn(self.decode_fn(b)) ** (-tau))
                            for b, occur in counts_minus.items()
                        )
                        / num_shots
                    )
                    prev_theta[i] += math.pi / 2

                    grad = -((F_plus - F_minus) / denom)
                    theta[i] = prev_theta[i] - lr * grad

                # ----------------------------------------------------------
                # Step 3: update progress bar
                # ----------------------------------------------------------
                best_this = min(counts, key=lambda b: self.cost_fn(self.decode_fn(b)))
                best_cost_this = self.cost_fn(self.decode_fn(best_this))

                pbar.set_postfix(
                    avg=f"{avg_cost:.3f}",
                    best=f"{best_cost_this:.3f}",
                )

                if verbose:
                    tqdm.write(
                        f"  [Iter {iteration + 1:4d}/{num_iterations}]  "
                        f"avg={avg_cost:.4f}  "
                        f"F={filtered_F:.6f}  "
                        f"lr={lr:.4f}  "
                        f"best={best_this} (cost={best_cost_this:.4f})"
                    )

                pbar.update(1)

        # ------------------------------------------------------------------
        # Final sampling at optimal parameters
        # ------------------------------------------------------------------
        final_qc = self._build_circuit(state_prep, theta, n, p)
        final_counts = self.runner.execute(final_qc, num_shots)
        best_bitstring = min(
            final_counts, key=lambda b: self.cost_fn(self.decode_fn(b))
        )
        best_cost = self.cost_fn(self.decode_fn(best_bitstring))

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
        qc = state_prep()
        self.ansatz(qc, theta, n, p)
        return qc
