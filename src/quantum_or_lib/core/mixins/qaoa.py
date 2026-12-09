"""
quantum_or_lib/core/mixins/qaoa.py

Interface mixin for problems solvable via QAOA.

Hamiltonians are represented as plain lists of (coefficient, pauli_string)
tuples, with no backend-specific types. Each runner or algorithm is
responsible for converting to its backend's native format.

Pauli string convention:
    - Characters: 'I', 'X', 'Y', 'Z'
    - Ordered from qubit 0 (leftmost) to qubit n-1 (rightmost)
    - Example: 'IZX' means X on qubit 0, Z on qubit 1, I on qubit 2
    - Length must equal num_qubits

Example:

    class TSPProblem(QuantumOptimizationProblem, QAOAMixin):
        def get_cost_hamiltonian(self):
            return [
                (1.0,  'ZZI'),
                (-0.5, 'IIZ'),
            ]
"""

from abc import ABC, abstractmethod
from quantum_or_lib.core.circuit import QCircuit


class QAOAMixin(ABC):
    """
    Interface for problems that support QAOA.

    Requires a cost Hamiltonian. The mixer Hamiltonian has a default
    (transverse X field) that can be overridden for subspace-preserving QAOA.
    """

    @abstractmethod
    def get_cost_hamiltonian(self) -> list:
        """
        Returns the cost Hamiltonian as a list of (coefficient, pauli_string) tuples.

        Args:
            None

        Returns:
            List of (float, str) tuples where each string has length num_qubits
            and contains only 'I', 'X', 'Y', 'Z' characters.

        Example:
            [(1.0, 'ZZI'), (-0.5, 'IZI'), (0.25, 'IIZ')]
        """
        pass

    def get_mixer_hamiltonian(self) -> list:
        """
        Returns the mixer Hamiltonian as a list of (coefficient, pauli_string) tuples.

        Default: standard transverse-field X mixer — one X term per qubit.
        Override to use any Pauli-string mixer, e.g. an XY-mixer for
        subspace-preserving QAOA (see primitives.mixers.xy_mixer). Terms that
        pairwise commute are applied exactly; otherwise QAOA applies them in
        the given order (one Trotter step per layer).

        Args:
            None

        Returns:
            List of (float, str) tuples representing the mixer Hamiltonian.
            Default is one (1.0, '...X...') term per qubit.
        """
        n = self.num_qubits
        return [(1.0, "I" * i + "X" + "I" * (n - i - 1)) for i in range(n)]

    def get_qaoa_state_preparation(self) -> QCircuit:
        """Default : uniform superposition"""
        qc = QCircuit(self.num_decision_qubits, name="StatePrep-QAOA")
        for i in range(self.num_decision_qubits):
            qc.h(i)
        return qc
