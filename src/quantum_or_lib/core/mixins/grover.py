"""
quantum_or_lib/core/mixins/grover.py

Interface mixin for problems solvable via Grover search or
quantum minimum finding.

Inherit alongside QuantumOptimizationProblem to declare support
for amplitude amplification based algorithms.

Example:

    class TSPProblem(QuantumOptimizationProblem, GroverMixin):
        def get_grover_oracle(self, threshold=None):
            qc = QCircuit(self.num_qubits)
            # build phase oracle marking states below threshold
            return qc
"""

from abc import ABC, abstractmethod
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.circuit import _Qubit


class GroverMixin(ABC):
    """
    Interface for problems that support Grover search or quantum minimum finding.

    The oracle must flip the phase of states corresponding to valid solutions.
    When used for minimum finding, it marks states whose cost is strictly
    below the given threshold.
    """

    @property
    def phase_flip_qubit(self) -> _Qubit:
        """
        Return the default qubit used for phase flip.

        Returns:
            Qubit where the phase_flip must happen.
        """
        return list(range(self.num_qubits))[self.num_qubits - 1 :]

    @abstractmethod
    def get_grover_oracle(self, threshold=None) -> QCircuit:
        """
        Builds and returns the phase oracle circuit.

        Args:
            threshold: optional cost threshold for quantum minimum finding.
                       If None, marks all feasible solutions regardless of cost.

        Returns:
            QCircuit implementing the phase oracle. Must flip the phase of
            all states satisfying the feasibility (and optionally cost) condition.
        """
        pass

    def get_grover_state_preparation(self) -> QCircuit:
        """
        Builds and returns the grover state preparation circuit.

        Returns:
            QCircuit implementing the state preparation. Must flip the phase of
            all states satisfying the feasibility (and optionally cost) condition.
        """
        n = self.num_decision_qubits
        print(self.backend)
        offset = 0
        decision_qubits = list(range(offset, offset + n))
        offset += n
        phase_flip_qubit = list(range(offset, offset + 1))
        qc = QCircuit(
            self.num_decision_qubits + 1, backend=self.backend, name="GroverStatePrep"
        )
        for i in range(len(decision_qubits)):
            qc.h(i)

        qc.x(phase_flip_qubit[0])
        qc.h(phase_flip_qubit[0])
        return qc
