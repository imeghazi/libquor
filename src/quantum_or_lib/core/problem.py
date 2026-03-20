"""
quantum_or_lib/core/problem.py

Minimal abstract base class for all quantum optimisation problems.

A problem class must inherit from QuantumOptimizationProblem and at least
one algorithm mixin from quantum_or_lib.core.mixins, depending on which
algorithms it wishes to support.

Example:

    from quantum_or_lib.core.problem import QuantumOptimizationProblem
    from quantum_or_lib.core.mixins.grover import GroverMixin
    from quantum_or_lib.core.mixins.qaoa import QAOAMixin

    class TSPProblem(QuantumOptimizationProblem, GroverMixin, QAOAMixin):
        @property
        def num_qubits(self) -> int:
            return ...

        def get_grover_oracle(self, threshold=None):
            ...

        def get_cost_hamiltonian(self):
            ...
"""

from abc import ABC, abstractmethod
from quantum_or_lib.core.circuit import QCircuit


class QuantumOptimizationProblem(ABC):
    """
    Minimal base class for all quantum OR problems.

    Only defines what every problem unconditionally must have:
    a name, a qubit count, and a default state preparation.
    Algorithm-specific methods are defined in mixins.
    """

    def __init__(self, name: str, backend: str = "pytket"):
        """
        Args:
            name:    human-readable name of the problem instance.
            backend: target backend for circuit construction,
                     'pytket' (default) or 'qiskit'.
        """
        self.name = name
        self.backend = backend

    @property
    @abstractmethod
    def num_decision_qubits(self) -> int:
        """Qubits representing the solution — the Grover diffuser acts on these only."""
        pass

    @property
    @abstractmethod
    def num_qubits(self) -> int:
        """
        Total number of qubits required to encode this problem.

        Returns:
            Number of qubits as a positive integer.
        """
        pass

    @abstractmethod
    def get_ancillas(self) -> list:
        """
        Returns qubit indices available as ancillas for algorithm-level operations
        (diffuser MCX, etc.). These qubits must always be in |0⟩ when borrowed —
        guaranteed since the oracle fully uncomputes before returning.

        Must return at least num_decision_qubits - 2 qubits.

        Returns:
            List of qubit indices.
        """
        pass

    def get_state_preparation(self) -> QCircuit:
        """
        Builds the initial state preparation circuit.

        Default: uniform superposition via Hadamard on all qubits.
        Override to use warm starts, Dicke states, or any other
        problem-specific initialisation.

        Returns:
            QCircuit preparing the initial quantum state.
        """
        qc = QCircuit(self.num_qubits, name="StatePrep")
        for i in range(self.num_decision_qubits):
            qc.h(i)
        return qc
