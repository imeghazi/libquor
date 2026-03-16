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


class GroverMixin(ABC):
    """
    Interface for problems that support Grover search or quantum minimum finding.

    The oracle must flip the phase of states corresponding to valid solutions.
    When used for minimum finding, it marks states whose cost is strictly
    below the given threshold.
    """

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
