"""
quantum_or_lib/core/mixins/fvqe.py

Interface mixin for problems solvable via FVQE
(Filtering Variational Quantum Eigensolver).

FVQE extends VQE by applying a filter operator to amplify contributions
from the target eigenstate before variational optimisation. This makes it
more robust for problems with dense spectra or near-degenerate ground states,
common in combinatorial optimisation.

Reference: Amaro et al. (2022) — "Filtering variational quantum algorithms
for combinatorial optimisation"

Hamiltonians follow the same (coefficient, pauli_string) convention as QAOAMixin.

Example:

    class TSPProblem(QuantumOptimizationProblem, FVQEMixin):
        def get_hamiltonian(self):
            return [(1.0, 'ZZI'), ...]

        def get_filter_order(self):
            return 3
"""

from abc import ABC, abstractmethod

import numpy as np
from quantum_or_lib.core.circuit import QCircuit
from math import pi


class FVQEMixin(ABC):
    """
    Interface for problems solvable via FVQE.

    Extends the VQE interface with a filter operator that suppresses
    high-energy eigenstates before variational optimisation.
    """

    @abstractmethod
    def get_hamiltonian(self) -> list:
        """
        Returns the problem Hamiltonian as a list of (coefficient, pauli_string) tuples.

        Args:
            None

        Returns:
            List of (float, str) tuples where each string has length num_qubits
            and contains only 'I', 'X', 'Y', 'Z' characters.

        Example:
            [(1.0, 'ZZI'), (-0.5, 'IZI'), (0.25, 'IIZ')]
        """
        pass

    def costs(self, bitstrings: list[str]) -> list[float]:
        """
        Cost of each bitstring, cost(decode(b)), in order. FVQE calls it once
        per measured batch. Override with a vectorized version when the
        problem can do better than one call per bitstring.

        Args:
            bitstrings: measured bitstrings.

        Returns:
            Costs in the same order (any sequence of floats).
        """
        return [self.cost(self.decode(b)) for b in bitstrings]

    def costs_from_bits(self, bits: np.ndarray) -> list[float]:
        """
        costs() of bitstrings given as a bit array: FVQE costs the outcomes
        of runner.execute_compiled through this method, on their bits
        (Counts.bits), without parsing the bitstrings.

        This default turns the rows into bitstrings and calls costs().
        Override it when the problem can decode bit arrays directly (e.g.
        TSPProblem with a vectorized encoding), with the same values.

        Args:
            bits: (B, n_bits) uint8 array, bits[b, j] = character j of
                  bitstring b.

        Returns:
            B costs, in row order (any sequence of floats).
        """
        if len(bits) == 0:
            return []
        chars = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8) + ord("0"))
        return self.costs([x.decode("ascii") for x in chars.view(f"S{chars.shape[1]}").ravel()])

    def get_filter_order(self) -> int:
        """
        Returns the order of the filter operator applied before optimisation.

        Higher order = stronger filtering of high-energy states, but deeper circuit.
        Override to tune this for your specific problem and hardware constraints.

        Args:
            None

        Returns:
            Filter order as a positive integer. Default is 1.
        """
        return 1

    def get_ansatz_parameters(self) -> dict:
        """
        Returns optional hints for ansatz construction and initialisation.

        Args:
            None

        Returns:
            Dict of ansatz hints. Default is an empty dict.
            Recognised keys (all optional):
                'num_layers' (int):   suggested number of ansatz repetitions.
                'initial_params' (list[float]): suggested initial parameter values.
        """
        return {}

    def get_ansatz(self):
        """
        _summary_

        Args:

        Returns

        """
        pass

    def get_fvqe_state_preparation(self) -> QCircuit:
        """
        Default: |0...0> on every qubit, the ansatz starts from zero.

        No classical bits: the algorithm adds the ones it measures into
        (QCircuit.ensure_clbits); VQE's exact estimation measures nothing.
        """
        return QCircuit(num_qubits=self.num_qubits, name="StatePrep-FVQE")

    def get_initial_params(p: int):
        """
        _summary_

        Args:

        Returns

        """
        return [pi] * p
