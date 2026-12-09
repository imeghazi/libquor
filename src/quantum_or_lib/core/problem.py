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

import itertools
import uuid
from abc import ABC, abstractmethod
from typing import Any

from quantum_or_lib.core.circuit import QCircuit


class QuantumOptimizationProblem(ABC):
    """
    Minimal base class for all quantum OR problems.

    Only defines what every problem unconditionally must have:
    a name, a qubit count, and a default state preparation.
    Algorithm-specific methods are defined in mixins.
    """

    _id_counter = itertools.count()

    def __init__(self, name: str, instance_id: str | None = None):
        """
        Args:
            name:    human-readable name of the problem instance.
        """
        self.name = name
        self._instance_id = instance_id or f"{name}-{uuid.uuid4().hex[:8]}"

    @property
    def instance_id(self) -> str:
        """
        Stable string identifier for this instance.

        Experiment uses this to group runs, cache ILP ground truth once per
        instance, and name shards. Defaults to a random id if none was set
        at construction — override via generate_instance()/from_file() to
        get reproducible ids (e.g. derived from a seed or filename) instead.
        """
        return self._instance_id

    @instance_id.setter
    def instance_id(self, value: str):
        """Set the instance identifier."""
        self._instance_id = value

    @property
    @abstractmethod
    def num_decision_qubits(self) -> int:
        """Qubits representing the solution — the Grover diffuser acts on these only."""

    @property
    @abstractmethod
    def num_decision_variables(self) -> int:
        """Value representing the size of the instance - (e.g number of cities for TPS,...)"""

    @property
    @abstractmethod
    def num_qubits(self) -> int:
        """
        Total number of qubits required to encode this problem.

        Returns:
            Number of qubits as a positive integer.
        """

    def get_ancillas(self) -> list:
        """
        Optional hint: qubit indices that are |0⟩ whenever an algorithm-level
        operation (diffuser MCX, etc.) runs — guaranteed when the oracle fully
        uncomputes before returning.

        Runners may borrow them to decompose multi-controlled gates; they are
        never required (simulators apply MCX natively and the Qiskit
        transpiler finds idle qubits by itself). Default: none.

        Returns:
            List of qubit indices, disjoint from the decision qubits.
        """
        return []

    @abstractmethod
    def solve_exactly(self) -> dict[str, Any]:
        """
        Solves the problem using the most efficient exact classical algorithm
        available for this specific problem (e.g., Held-Karp for TSP).

        This serves as the classical ground truth to benchmark quantum algorithms.

        Returns:
            Dict with at least:
                "solution": the optimal solution, in the same form as
                            decode() returns (tour, cover bitstring...).
                "cost":     its cost.
            plus any problem-specific keys (solve time, aliases...).
        """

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
    def draw_solution(self, solution, filepath: str, optimal_solution=None):
        """
        Draws a decoded solution to an image file.

        Args:
            solution:         decoded solution (as returned by decode()).
            filepath:         output image path; folders are created.
            optimal_solution: optional optimal solution to show alongside
                              (solve_exactly()["solution"]).
        """

    @abstractmethod
    def cost(self, solution) -> float:
        """
        Computes the cost of a decoded solution.
        The solution type depends on the problem — tour list for TSP,
        node set for vertex cover, etc.
        """

    @abstractmethod
    def decode(self, bitstring: str):
        """
        Decodes a measurement bitstring into a solution object.
        May depend on the encoding strategy.
        """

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

    def get_state_preparation(self) -> QCircuit:
        """
        Builds the initial state preparation circuit.

        Default: uniform superposition via Hadamard on all qubits.
        Override to use warm starts, Dicke states, or any other
        problem-specific initialisation.

        Returns:
            QCircuit preparing the initial quantum state.
        """
        qc = QCircuit(self.num_decision_qubits, name="StatePrep")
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
        """
        Load every file of a directory with from_file().

        Files that from_file() cannot load are skipped silently.

        Args:
            dirpath:  directory to scan (non-recursive, sorted by name).
            **kwargs: forwarded to from_file().

        Returns:
            List of loaded problem instances.
        """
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
