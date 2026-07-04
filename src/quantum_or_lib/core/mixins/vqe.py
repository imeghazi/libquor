"""
quantum_or_lib/core/mixins/vqe.py

Interface mixin for problems solvable via VQE (Variational Quantum Eigensolver).

VQE finds the ground state (minimum eigenvalue) of a Hamiltonian by
variationally optimising a parameterised ansatz circuit. The problem provides
the Hamiltonian; the algorithm and ansatz are provided by the lib.

Hamiltonians follow the same (coefficient, pauli_string) convention as QAOAMixin.

Example:

    class IsingProblem(QuantumOptimizationProblem, VQEMixin):
        def get_hamiltonian(self):
            return [
                (-1.0, 'ZZ'),
                (-0.5, 'XI'),
                (-0.5, 'IX'),
            ]
"""

from abc import ABC, abstractmethod
from quantum_or_lib.core.circuit import QCircuit


class VQEMixin(ABC):
    """
    Interface for problems solvable via VQE.

    The ground state energy of the returned Hamiltonian corresponds to
    the optimal solution cost.
    """

    @abstractmethod
    def get_hamiltonian(self) -> list:
        """
        Returns the problem Hamiltonian as a list of (coefficient, pauli_string) tuples.

        The ground state (minimum eigenvalue) of this Hamiltonian encodes
        the optimal solution.

        Args:
            None

        Returns:
            List of (float, str) tuples where each string has length num_qubits
            and contains only 'I', 'X', 'Y', 'Z' characters.

        Example:
            [(-1.0, 'ZZ'), (-0.5, 'XI'), (-0.5, 'IX')]
        """
        pass

    def get_ansatz_parameters(self) -> dict:
        """
        Returns optional hints for ansatz construction and initialisation.

        Override to suggest the number of layers, initial parameter values,
        or any other ansatz configuration specific to this problem structure.
        The algorithm is free to ignore these hints.

        Args:
            None

        Returns:
            Dict of ansatz hints. Default is an empty dict.
            Recognised keys (all optional):
                'num_layers' (int):   suggested number of ansatz repetitions.
                'initial_params' (list[float]): suggested initial parameter values.
        """
        return {}

    def get_vqe_state_preparation(self) -> QCircuit:
        """Default : uniform superposition"""
        qc = QCircuit(self.num_decision_qubits, name="StatePrep-VQE")
        for i in range(self.num_decision_qubits):
            qc.h(i)
        return qc
