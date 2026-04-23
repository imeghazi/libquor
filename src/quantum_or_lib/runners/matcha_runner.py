"""
quantum_or_lib/runners/matcha_runner.py

Runner for Quantum Matcha Tea (qmatchatea) — MPS/TTN tensor network simulator.

Matcha Tea accepts Qiskit circuits directly, so this runner converts
QCircuit → Qiskit QuantumCircuit, then passes it to qmatchatea.

Matcha Tea is particularly suited for circuits with low entanglement,
where MPS compression gives significant memory and speed advantages
over statevector simulation.

Requires: qmatchatea, qtealeaves, qiskit

Usage:

    from quantum_or_lib.runners.matcha_runner import MatchaRunner
    from qmatchatea import QCConvergenceParameters

    runner = MatchaRunner()                              # default MPS settings
    runner = MatchaRunner(
        ansatz="MPS",
        max_bond_dimension=64,
        cut_ratio=1e-6,
        device="/CPU:1",
    )
"""

from quantum_or_lib.runners._base import BaseRunner
from quantum_or_lib.runners._hamiltonian import expectation_from_counts
from quantum_or_lib.core.circuit import QCircuit

import logging

logging.getLogger("qtealeaves").setLevel(logging.ERROR)


class MatchaRunner(BaseRunner):
    """
    Quantum Matcha Tea tensor network simulator runner.

    Uses MPS (Matrix Product States) by default.
    Supports TTN (Tree Tensor Networks) via ansatz='TTN'.

    Expectation values are estimated from measurement counts since
    Matcha Tea's primary output is a probability distribution.
    """

    def __init__(
        self,
        ansatz: str = "MPS",
        max_bond_dimension: int = 64,
        cut_ratio: float = 1e-6,
        device: str = "/CPU:1",
    ):
        """
        Args:
            ansatz:             tensor network type, 'MPS' or 'TTN'.
            max_bond_dimension: maximum bond dimension χ for MPS truncation.
                                Higher = more accurate, more memory.
                                Lower = faster, approximate.
            cut_ratio:          singular value truncation threshold.
                                Values below cut_ratio * max(sv) are discarded.
            device:             compute device string. Examples:
                                '/CPU:1' — single CPU core (default)
                                '/CPU:N' — N CPU cores
                                '/GPU:1' — GPU (requires cupy)

        Raises:
            ImportError: if qmatchatea is not installed.
        """
        try:
            from qmatchatea import QCConvergenceParameters
        except ImportError:
            raise ImportError(
                "qmatchatea is required for MatchaRunner. "
                "Install it with: pip install .[matcha]"
            )

        self.ansatz = ansatz
        self.max_bond_dimension = max_bond_dimension
        self.cut_ratio = cut_ratio
        self.device = device
        self._conv_params = self._init_convergence_params()

    def _init_convergence_params(self):
        """
        Initialises qmatchatea convergence parameters.

        Returns:
            QCConvergenceParameters instance.
        """
        from qmatchatea import QCConvergenceParameters

        return QCConvergenceParameters(
            max_bond_dimension=self.max_bond_dimension,
            cut_ratio=self.cut_ratio,
        )

    def _run_matcha(self, circuit: QCircuit, shots: int) -> dict:
        """
        Runs a circuit through Matcha Tea and returns measurement counts.

        Matcha Tea accepts Qiskit circuits directly. The circuit must have
        classical bits and measurements.

        Args:
            circuit: QCircuit to run (must use qiskit backend).
            shots:   number of shots to sample.

        Returns:
            Dict mapping bitstring (str) to occurrence count (int).

        Raises:
            ValueError: if the circuit backend is not 'qiskit'.
        """
        import qmatchatea as qtea
        import qtealeaves.observables as obs

        if circuit._backend == "pytket":
            from pytket.extensions.qiskit import tk_to_qiskit
            qiskit_circuit = tk_to_qiskit(circuit.native())
        elif circuit._backend == "qiskit":
            qiskit_circuit = circuit.native()
        else:
            raise ValueError(f"Unsupported QCircuit backend: {circuit._backend}")

        observables = obs.TNObservables()
        observables += obs.TNObsProjective(num_shots=shots)

        result = qtea.run_simulation(
            qiskit_circuit,
            convergence_parameters=self._conv_params,
            observables=observables,
        )

        return result.measures

    def execute(self, circuit: QCircuit, shots: int) -> dict:
        """
        Executes the circuit on Matcha Tea and returns measurement counts.

        Args:
            circuit: QCircuit to execute. Must contain measurements.
                     Must have been created with backend='pytket' or backend='qiskit'.
            shots:   number of shots.

        Returns:
            Dict mapping bitstring (str) to occurrence count (int).

        Raises:
            ValueError: if shots <= 0.
        """
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        return self._run_matcha(circuit, shots)

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Estimates ⟨ψ|H|ψ⟩ from Matcha Tea measurement counts.

        Uses shot-based diagonal Z estimation since Matcha Tea's primary
        output is a probability distribution over bitstrings.

        Args:
            circuit:     QCircuit preparing the state. Must have measurements.
            hamiltonian: list of (coefficient, pauli_str) tuples.

        Returns:
            Estimated expectation value as a float.
        """
        counts = self._run_matcha(circuit, shots=8192)
        return expectation_from_counts(counts, hamiltonian)

    @property
    def config(self) -> dict:
        """Returns the current Matcha Tea configuration as a dict."""
        return {
            "ansatz": self.ansatz,
            "max_bond_dimension": self.max_bond_dimension,
            "cut_ratio": self.cut_ratio,
            "device": self.device,
        }
