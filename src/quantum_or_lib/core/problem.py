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
from typing import Any, Dict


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

    @abstractmethod
    def solve_exactly(self) -> Dict[str, Any]:
        """
        Solves the problem using the most efficient exact classical algorithm
        available for this specific problem (e.g., Held-Karp for TSP).

        This serves as the classical ground truth to benchmark quantum algorithms.

        Returns:
            A dictionary containing the exact solution, the optimal cost,
            and execution metrics.
        """
        pass
    
    
    def format_solution(self, decoded) -> str:
        """
        Returns a human-readable string for the decoded solution.
        Override in the problem class for prettier output.

        Args:
            decoded: output of decoding function().

        Returns:
            Formatted string. Default uses str().
        """
        return str(decoded)

    @abstractmethod
    def draw_solution(self, solution: str):
        """_summary_

        Args:
            solution (str): _description_
        """
        pass

    @abstractmethod
    def cost(self, solution) -> float:
        """
        Computes the cost of a decoded solution.
        The solution type depends on the problem — tour list for TSP,
        node set for vertex cover, etc.
        """
        pass

    @abstractmethod
    def decode(self, bitstring: str):
        """
        Decodes a measurement bitstring into a solution object.
        May depend on the encoding strategy.
        """
        pass

    @abstractmethod
    def is_feasible(self, bitstring: str, threshold) -> bool:
        """
        Checks whether a bitstring encodes a valid solution of the problem below threshold.

        Args:
            bitstring: string of '0'/'1'.
            threshold: maximum allowed solution's cost.
                       If None, only checks solution validity.

        Returns:
            True iff the solution doesn't violate any constraint and its cost is
            < threshold.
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
        qc = QCircuit(self.num_decision_qubits, backend=self.backend, name="StatePrep")
        for i in range(self.num_decision_qubits):
            qc.h(i)
        return qc

    @classmethod
    def generate_instance(cls, *args, **kwargs) -> "QuantumOptimizationProblem":
        """
        Generates a random problem instance.
        Override in problem classes that support random generation.

        Raises:
            NotImplementedError: if the problem does not support generation.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not support generate_instance()."
        )

    @classmethod
    def from_file(cls, filepath: str, **kwargs) -> "QuantumOptimizationProblem":
        """
        Loads a problem instance from file.
        Override in problem classes that support standard file formats.

        Raises:
            NotImplementedError: if the problem does not support file loading.
        """
        raise NotImplementedError(f"{cls.__name__} does not support from_file().")

    @classmethod
    def from_directory(cls, dirpath: str, **kwargs) -> list:
        import os

        instances = []
        for f in sorted(os.listdir(dirpath)):
            path = os.path.join(dirpath, f)
            if os.path.isfile(path):
                try:
                    instances.append(cls.from_file(path, **kwargs))
                except Exception:
                    pass
        return instances
