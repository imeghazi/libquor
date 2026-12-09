"""
quantum_or_lib/algorithms/grover.py

Quantum Minimum Finding via Grover search (Durr & Hoyer 1996).

Outer loop — runs as long as improvements are found:
    Inner loop — m starts at 1, grows by x4/3 each step up to sqrt(2^n):
        1. Pick a random number of Grover iterations in [1, ceil(m)]
        2. Run the oracle + diffuser circuit
        3. If the measurement is a valid solution below the current threshold:
           update the threshold and restart the outer loop

Terminates when the inner loop exhausts its full budget without improvement.

Usage:

    from quantum_or_lib.algorithms.grover import Grover
    from quantum_or_lib.core.output import OutputLevel

    algorithm = Grover(
        problem=my_problem,
        runner=my_runner,
        cost_fn=lambda bits: my_cost(bits),
        feasibility_fn=lambda bits, threshold: is_valid(bits) and cost(bits) < threshold,
    )
    result = algorithm.run(num_shots=1024, output_level=OutputLevel.VERBOSE)
"""

import math
import random

from tqdm import tqdm

from quantum_or_lib.algorithms._base import BaseAlgorithm
from quantum_or_lib.algorithms._result import OptimizationResult
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.qmf import QMFMixin
from quantum_or_lib.core.output import OutputLevel


class QMF(BaseAlgorithm):
    """
    Quantum Minimum Finding via the Durr-Hoyer algorithm.

    The outer loop keeps searching as long as improvements are found.
    The inner loop randomly picks iteration counts following the
    Durr-Hoyer schedule, stopping as soon as a better feasible
    solution is measured.
    """

    def __init__(self, problem, runner, feasibility_fn):
        """
        Args:
            problem:        QuantumOptimizationProblem implementing QMFMixin.
            runner:         runner providing execute(circuit, shots) -> counts.
            feasibility_fn: callable(bitstring: str, threshold: float) -> bool.
                            Returns True if the bitstring is a valid solution
                            strictly below the given threshold.

        Raises:
            TypeError: if problem does not implement QMFMixin.
        """
        if not isinstance(problem, QMFMixin):
            raise TypeError(
                f"Grover requires the problem to implement QMFMixin "
                f"(get_grover_oracle). Got {type(problem).__name__}."
            )
        super().__init__(problem, runner)
        self.feasibility_fn = feasibility_fn

    def run(
        self,
        initial_threshold: float | None = None,
        num_shots: int = 1024,
        state_prep=None,
        output_level: OutputLevel = OutputLevel.COMPACT,
    ) -> OptimizationResult:
        """
        Runs Quantum Minimum Finding.

        Args:
            initial_threshold: starting cost upper bound. The algorithm searches
                               for solutions strictly below this value.
                               If None, the problem must provide one via
                               get_grover_oracle(threshold=None) marking all
                               feasible states.
            num_shots:         number of measurement shots per circuit execution.
            state_prep:        optional callable returning a state preparation
                               QCircuit. Defaults to problem.get_qmf_state_preparation().
            output_level:      OutputLevel.COMPACT  — progress bar only (default).
                               OutputLevel.VERBOSE  — progress bar + iteration details.
                               OutputLevel.DEBUG    — verbose + raw counts and circuit info.

        Returns:
            OptimizationResult with:
                final_best_bitstring: best feasible solution found.
                final_best_cost:      cost of final_best_bitstring.
                final_counts:         measurement counts from the last improving run.
                histories:            {"energy_history": best cost recorded each
                                      time an improvement was found}.
                final_params:         None (Grover has no continuous parameters).

        Raises:
            ValueError: if num_shots <= 0.
        """
        if num_shots <= 0:
            raise ValueError(f"num_shots must be positive, got {num_shots}.")

        show_verbose = output_level != OutputLevel.COMPACT
        show_debug = output_level == OutputLevel.DEBUG

        if state_prep is None:
            state_prep = self.problem.get_qmf_state_preparation

        n = self.problem.num_decision_qubits
        inner_budget = math.floor(math.sqrt(2**n))
        threshold = initial_threshold
        best = None
        best_cost = float("inf")
        best_counts = {}
        energy_history = []
        outer_iter = 0

        print(f"\n[Grover — {self.problem.name}]")
        if show_verbose and threshold is not None:
            print(
                f"Decision qubits: {n}  |  Inner budget: {inner_budget}  |  Initial threshold: {threshold}"
            )

        if show_debug:
            circuit = self.build_circuit(threshold=threshold, k=1)
            circuit.draw(output="mpl", filename="./img/circuit-grover.png", scale=0.2)

        improved = True
        while improved:
            improved = False
            outer_iter += 1

            if show_verbose:
                print(f"\n  Outer iteration {outer_iter} — searching below {threshold}")

            m = 1.0
            pbar = tqdm(
                total=inner_budget,
                desc=f"  Outer {outer_iter}",
                unit="step",
                leave=show_verbose,
                bar_format="{l_bar}{bar}| {n:.0f}/{total} steps [{elapsed}<{remaining}]",
            )

            while m <= inner_budget:
                n_grover = random.randint(1, math.ceil(m))
                circuit = self._build_grover_circuit(state_prep, threshold, n_grover)
                counts = self.runner.execute(circuit, num_shots)
                candidate = max(counts, key=counts.get)

                if show_verbose:
                    pbar.set_postfix(m=f"{m:.1f}", grover_iters=n_grover)
                if show_debug:
                    top_counts = dict(
                        sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
                    )
                    tqdm.write(
                        f"    counts={top_counts}{'...' if len(counts) > 5 else ''}"
                    )

                if self.feasibility_fn(candidate, threshold):
                    cost = self.problem.cost(self.problem.decode(candidate))
                    best = candidate
                    best_cost = cost
                    best_counts = counts
                    threshold = cost
                    energy_history.append(best_cost)
                    improved = True

                    pbar.set_postfix(status=f" cost={cost:.4f}")
                    pbar.close()
                    print(f"  Done. Improvement: {candidate}  cost={cost:.4f}")
                    break
                else:
                    if show_verbose:
                        pbar.set_postfix(m=f"{m:.1f}", status="✗")

                m_prev = m
                m *= 4 / 3
                pbar.update(m - m_prev)

            if not improved:
                pbar.close()
                if show_verbose:
                    print("  Inner budget exhausted — no improvement.")

        print(f"\n{'─' * 50}")
        if best is not None:
            print(
                f"  Best: {best}  |  Cost: {best_cost:.4f}  |  Outer iterations: {outer_iter}"
            )
        else:
            print("  No feasible solution found.")
        print(f"{'─' * 50}\n")

        return OptimizationResult(
            final_best_bitstring=best if best is not None else "",
            final_best_cost=best_cost,
            final_counts=best_counts,
            histories={"energy_history": energy_history},
            final_params=None,
        )

    def _build_grover_circuit(self, state_prep, threshold, k: int) -> QCircuit:
        """
        Builds a Grover circuit: state prep followed by k oracle+diffuser rounds.

        Args:
            state_prep: callable returning the initial state QCircuit.
            threshold:  current cost threshold passed to the oracle.
            k:          number of Grover iterations (oracle + diffuser).

        Returns:
            QCircuit implementing the Grover search.
        """
        total_qubits = self.problem.num_qubits
        decision_qubits = self.problem.num_decision_qubits
        ancillas = self.problem.get_ancillas()

        qc = QCircuit(total_qubits, decision_qubits)
        state_prep_circuit = state_prep()
        oracle = self.problem.get_grover_oracle(threshold=threshold)

        qc.append(
            state_prep_circuit,
            list(range(decision_qubits))
            + list(range(total_qubits))[total_qubits - 1 :],
        )
        for _ in range(k):
            qc.append(oracle, list(range(total_qubits)))
            self._apply_diffuser(qc, decision_qubits, ancillas)

        qc.ensure_clbits(decision_qubits)
        qc.measure_all(
            list(range(decision_qubits)),
            list(range(decision_qubits)),
        )

        return qc

    def _apply_diffuser(self, qc, n: int, ancillas: list | None = None):
        """
        Applies the Grover diffuser (inversion about the mean) in place.
        H·X·MCZ·X·H where MCZ = H·MCX·H on last qubit.

        Args:
            qc:       QCircuit to append gates to.
            n:        number of decision qubits.
            ancillas: optional hint: clean qubits a runner may borrow for the MCX.

        Returns:
            None. Modifies qc in place.
        """
        for i in range(n):
            qc.h(i)
            qc.x(i)
        controls = list(range(n - 1))
        hint = [a for a in (ancillas or []) if a >= n][: max(0, len(controls) - 2)]
        qc.h(n - 1)
        qc.mcx(controls, n - 1, hint)
        qc.h(n - 1)
        for i in range(n):
            qc.x(i)
            qc.h(i)

    def build_circuit(self, threshold, k: int, state_prep=None) -> QCircuit:
        """
        Public helper: build the Grover circuit for a threshold and k iterations.

        Args:
            threshold:  oracle threshold (marks states with cost below it).
            k:          number of Grover iterations.
            state_prep: state preparation callable. Defaults to the problem's
                        get_qmf_state_preparation.

        Returns:
            The QCircuit.
        """
        if state_prep is None:
            state_prep = self.problem.get_qmf_state_preparation
        return self._build_grover_circuit(state_prep, threshold, k)
