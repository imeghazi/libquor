"""
quantum_or_lib/runners/aer_runner.py

Runner for Qiskit Aer local simulator.

Uses the modern Qiskit primitives API:
    - StatevectorSampler  for shot-based measurement counts
    - StatevectorEstimator for exact expectation values (statevector mode)

Requires: qiskit, qiskit-aer

Usage:

    from quantum_or_lib.runners.aer_runner import AerRunner

    runner = AerRunner()                                          # MPS (default)
    runner = AerRunner(method="statevector")                      # exact statevector
    runner = AerRunner(method="qasm_simulator")                   # shot-based
"""

from quantum_or_lib.runners._base import BaseRunner
from quantum_or_lib.runners._hamiltonian import (
    to_sparse_pauli_op,
    expectation_from_counts,
)
from quantum_or_lib.core.circuit import QCircuit


class AerRunner(BaseRunner):
    """
    Local Qiskit Aer simulator runner.

    By default uses the MPS (matrix_product_state) method, which is
    memory-efficient for circuits with low entanglement.
    Set method='statevector' for exact simulation (exponential memory).

    Expectation values use StatevectorEstimator when method='statevector'.
    For MPS or qasm methods, set use_shots_for_expval=True to estimate
    from counts instead.
    """

    def __init__(
        self,
        method: str = "matrix_product_state",
        use_shots_for_expval: bool = False,
        seed: int = None,
    ):
        """
        Args:
            method:               Aer simulation method.
                                  'matrix_product_state' (default) — MPS,
                                  efficient for low-entanglement circuits.
                                  'statevector' — exact simulation, exponential memory.
                                  'qasm_simulator' — shot-based sampling.
            use_shots_for_expval: if True, estimates expectation values from
                                  measurement counts instead of StatevectorEstimator.
                                  Set this to True when using MPS or qasm methods.
            seed:                 optional random seed for reproducibility.

        Raises:
            ImportError: if qmatchatea is not installed.
        """

        try:
            from qiskit_aer import AerSimulator
        except ImportError:
            raise ImportError(
                "qiskit-aer is required for AerRunner. "
                "Install it with: pip install .[qiskit]"
            )

        self.method = method
        self.use_shots_for_expval = use_shots_for_expval
        self.seed = seed
        self._backend = self._init_backend()

    def _init_backend(self):
        """
        Initialises the Aer backend.

        Returns:
            AerSimulator instance.
        """
        from qiskit_aer import AerSimulator

        kwargs = {"method": self.method}
        if self.seed is not None:
            kwargs["seed_simulator"] = self.seed
        return AerSimulator(**kwargs)

    def _to_qiskit(self, circuit: QCircuit):
        """
        Converts a QCircuit to a Qiskit QuantumCircuit, transpiled for Aer.

        Args:
            circuit: QCircuit to convert.

        Returns:
            Transpiled Qiskit QuantumCircuit.
        """
        from qiskit import transpile

        qiskit_circuit = circuit.native()
        return transpile(qiskit_circuit, self._backend)

    def execute(self, circuit: QCircuit, shots: int) -> dict:
        """
        Executes the circuit on Aer and returns measurement counts.

        Args:
            circuit: QCircuit to execute. Must contain measurements.
            shots:   number of shots.

        Returns:
            Dict mapping bitstring (str) to occurrence count (int).

        Raises:
            ValueError: if shots <= 0.
        """

        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        from qiskit import transpile

        if circuit._backend == "pytket":
            from pytket.extensions.qiskit import tk_to_qiskit
            qiskit_circuit = tk_to_qiskit(circuit.native())
        elif circuit._backend == "qiskit":
            qiskit_circuit = circuit.native()
        else:
            raise ValueError(f"Unsupported backend: {circuit._backend}")

        transpiled = transpile(qiskit_circuit, self._backend)
        job = self._backend.run(transpiled, shots=shots)
        result = job.result()
        counts = result.get_counts()

        return counts

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Computes the expectation value ⟨ψ|H|ψ⟩.

        Uses StatevectorEstimator for exact results by default,
        or shot-based estimation if use_shots_for_expval=True.

        Args:
            circuit:     QCircuit preparing the state (no measurements needed).
            hamiltonian: list of (coefficient, pauli_str) tuples.

        Returns:
            Expectation value as a float.
        """
        if self.use_shots_for_expval:
            # Add measurements and use sampler

            meas_circuit = circuit  # assume already has measurements
            counts = self.execute(meas_circuit, shots=8192)
            return expectation_from_counts(counts, hamiltonian)

        from qiskit.primitives import StatevectorEstimator
        from qiskit import transpile

        operator = to_sparse_pauli_op(hamiltonian)
        qiskit_circuit = circuit.native()
        transpiled = transpile(qiskit_circuit, self._backend)

        estimator = StatevectorEstimator()
        job = estimator.run([(transpiled, operator)])
        result = job.result()

        return float(result[0].data.evs)
