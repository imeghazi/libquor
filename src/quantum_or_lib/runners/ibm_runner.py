"""
quantum_or_lib/runners/ibm_runner.py

Runner for real IBM Quantum hardware via qiskit_ibm_runtime.

Uses the IBM Runtime primitives:
    - SamplerV2  for shot-based measurement counts
    - EstimatorV2 for expectation values

Authentication is handled via QiskitRuntimeService, which reads
your saved IBM Quantum account credentials.

Requires: qiskit, qiskit-ibm-runtime

Usage:

    from quantum_or_lib.runners.ibm_runner import IBMRunner

    # Use least busy backend
    runner = IBMRunner(token="your_token")

    # Use specific backend
    runner = IBMRunner(token="your_token", backend_name="ibm_kyoto")

    # Use already-loaded service
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(token="your_token")
    runner  = IBMRunner(service=service, backend_name="ibm_kyoto")
"""

from quantum_or_lib.runners._base import BaseRunner
from quantum_or_lib.runners._hamiltonian import to_sparse_pauli_op
from quantum_or_lib.core.circuit import QCircuit


class IBMRunner(BaseRunner):
    """
    IBM Quantum hardware runner using qiskit_ibm_runtime primitives.

    Circuits are transpiled for the target backend before execution.
    Uses SamplerV2 and EstimatorV2 (modern Runtime API).
    """

    def __init__(
        self,
        token: str = None,
        instance: str = None,
        backend_name: str = None,
        service=None,
        resilience_level: int = 1,
    ):
        """
        Args:
            token:            IBM Quantum API token. If None, uses previously
                              saved credentials via QiskitRuntimeService().
            instance:         IBM Quantum instance (CRN). Optional.
            backend_name:     name of the backend to use (e.g. 'ibm_kyoto').
                              If None, selects the least busy real backend.
            service:          optional pre-initialised QiskitRuntimeService.
                              If provided, token and instance are ignored.
            resilience_level: error mitigation level for the Estimator (0-2).
                              0 = no mitigation, 1 = basic (default), 2 = full.

        Raises:
            ValueError: if neither token nor service is provided and no
                        saved credentials exist.
            ImportError: if qmatchatea is not installed.
        """
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError:
            raise ImportError(
                "qiskit-ibm is required for IbmRunner. "
                "Install it with: pip install .[ibm]"
            )
        self.resilience_level = resilience_level
        self._service = self._init_service(token, instance, service)
        self._backend = self._init_backend(backend_name)

    def _init_service(self, token, instance, service):
        """
        Initialises or reuses a QiskitRuntimeService.

        Args:
            token:    IBM API token (optional if saved credentials exist).
            instance: IBM Quantum instance (optional).
            service:  pre-initialised service (optional).

        Returns:
            QiskitRuntimeService instance.
        """
        from qiskit_ibm_runtime import QiskitRuntimeService

        if service is not None:
            return service
        kwargs = {}
        if token:
            kwargs["token"] = token
        if instance:
            kwargs["instance"] = instance
        return QiskitRuntimeService(**kwargs)

    def _init_backend(self, backend_name):
        """
        Selects the target backend by name or least busy.

        Args:
            backend_name: backend name, or None for least busy.

        Returns:
            IBM backend instance.
        """
        if backend_name:
            return self._service.backend(backend_name)
        # Select least busy real backend with enough qubits
        return self._service.least_busy(simulator=False, operational=True)

    def _to_qiskit(self, circuit: QCircuit):
        """
        Transpiles a QCircuit for the target IBM backend.

        Args:
            circuit: QCircuit to transpile.

        Returns:
            ISA (Instruction Set Architecture) transpiled QuantumCircuit.
        """
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        pm = generate_preset_pass_manager(optimization_level=1, backend=self._backend)
        return pm.run(circuit.native())

    def execute(self, circuit: QCircuit, shots: int) -> dict:
        """
        Executes the circuit on IBM hardware and returns measurement counts.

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

        from qiskit_ibm_runtime import SamplerV2 as Sampler

        transpiled = self._to_qiskit(circuit)
        sampler = Sampler(mode=self._backend)
        job = sampler.run([transpiled], shots=shots)
        result = job.result()

        counts_raw = result[0].data
        reg_name = list(counts_raw.keys())[0]
        counts = counts_raw[reg_name].get_counts()

        return counts

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Computes ⟨ψ|H|ψ⟩ on IBM hardware using EstimatorV2.

        Args:
            circuit:     QCircuit preparing the state (no measurements needed).
            hamiltonian: list of (coefficient, pauli_str) tuples.

        Returns:
            Expectation value as a float.
        """
        from qiskit_ibm_runtime import EstimatorV2 as Estimator

        operator = to_sparse_pauli_op(hamiltonian)
        transpiled = self._to_qiskit(circuit)
        # Apply layout to observable after transpilation
        operator = operator.apply_layout(transpiled.layout)

        estimator = Estimator(mode=self._backend)
        estimator.options.resilience_level = self.resilience_level

        job = estimator.run([(transpiled, operator)])
        result = job.result()

        return float(result[0].data.evs)

    @property
    def backend_name(self) -> str:
        """Returns the name of the selected backend."""
        return self._backend.name
