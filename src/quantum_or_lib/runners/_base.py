"""
quantum_or_lib/runners/_base.py

Abstract base class for all runners.
Not part of the public API.

Every runner must implement:
    execute(circuit, shots)                   -> dict[str, int]
    expectation_value(circuit, hamiltonian)   -> float

And optionally:
    filtered_expectation_value(circuit, hamiltonian, filter_order) -> float
    (required only for FVQE — raises NotImplementedError by default)
"""

from abc import ABC, abstractmethod
from quantum_or_lib.core.circuit import QCircuit


class BaseRunner(ABC):
    """
    Minimal contract every runner must satisfy.

    A runner is responsible for:
        - Translating a QCircuit into its backend's native format
        - Executing the circuit and returning measurement counts
        - Computing expectation values of Hamiltonians

    Algorithms never import backend libraries directly —
    all backend-specific code lives exclusively in runners.
    """

    @abstractmethod
    def execute(self, circuit: QCircuit, shots: int) -> dict:
        """
        Executes the circuit and returns measurement counts.

        Args:
            circuit: QCircuit to execute. Must have classical bits for measurement.
            shots:   number of times to sample the circuit.

        Returns:
            Dict mapping bitstring (str) to occurrence count (int).
            Example: {'00': 512, '11': 512}

        Raises:
            ValueError: if shots <= 0.
        """
        pass

    @abstractmethod
    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Computes the expectation value ⟨ψ|H|ψ⟩ for the given circuit and Hamiltonian.

        Args:
            circuit:     QCircuit preparing the state |ψ⟩.
            hamiltonian: list of (coefficient, pauli_str) tuples.
                         pauli_str contains only 'I', 'X', 'Y', 'Z'.

        Returns:
            Expectation value as a float.
        """
        pass

    """def filtered_expectation_value(
        self, circuit: QCircuit, hamiltonian: list, filter_order: int
    ) -> float:

        Computes the filtered expectation value used by FVQE.

        Default implementation raises NotImplementedError.
        Override in runners that support FVQE.

        Args:
            circuit:      QCircuit preparing the state.
            hamiltonian:  list of (coefficient, pauli_str) tuples.
            filter_order: order of the filter operator.

        Returns:
            Filtered expectation value as a float.

        Raises:
            NotImplementedError: if the runner does not implement this method.

        raise NotImplementedError(
            f"{type(self).__name__} does not implement filtered_expectation_value. "
            f"This is required for FVQE. Override this method in your runner."
        )
        """
