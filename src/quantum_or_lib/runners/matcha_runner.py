"""
quantum_or_lib/runners/matcha_runner.py

Runner for Quantum Matcha Tea (qmatchatea) — MPS/TTN tensor network simulator.

Matcha Tea accepts Qiskit circuits directly. This runner converts the pure
QCircuit IR into a Qiskit QuantumCircuit, and passes it to qmatchatea.

Supports pre-compiled parameterized circuits for variational algorithms.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.runners._hamiltonian import expectation_from_counts
from quantum_or_lib.core.circuit import QCircuit

import logging
from quantum_or_lib.utils.optional import require

logging.getLogger("qtealeaves").setLevel(logging.ERROR)


class MatchaRunner(BaseRunner):
    """
    Quantum Matcha Tea tensor network simulator runner.

    Uses MPS (Matrix Product States) by default.
    Supports TTN (Tree Tensor Networks) via ansatz='TTN'.
    """

    def __init__(
        self,
        ansatz: str = "MPS",
        max_bond_dimension: int = 64,
        cut_ratio: float = 1e-6,
        device: str = "cpu",
    ):
        """
        Args:
            ansatz:             tensor network ansatz, "MPS" or "TTN".
            max_bond_dimension: maximum bond dimension kept after truncation.
            cut_ratio:          singular-value cut ratio for truncation.
            device:             "cpu" or "gpu" (gpu needs cupy).

        Raises:
            ImportError: if qmatchatea is not installed (requires qiskit<2).
        """
        require("qmatchatea", "matcha", feature="MatchaRunner (needs qiskit<2)")
        print("Backend: MatchaRunner")
        print("==================================")

        self.ansatz = ansatz
        self.max_bond_dimension = max_bond_dimension
        self.cut_ratio = cut_ratio
        self.device = device
        self._conv_params = self._init_convergence_params()
        self._backend = self._init_backend()

    def _init_convergence_params(self):
        """Build the QMatchaTea convergence parameters (bond dimension, cut ratio)."""
        from qmatchatea import QCConvergenceParameters

        return QCConvergenceParameters(
            max_bond_dimension=self.max_bond_dimension,
            cut_ratio=self.cut_ratio,
        )

    def _init_backend(self):
        """Build the QMatchaTea backend (ansatz and device)."""
        from qmatchatea import QCBackend

        return QCBackend(ansatz=self.ansatz, device=self.device)

    def _simulate(self, native_qc, shots: int) -> dict[str, int]:
        """
        Run a bound Qiskit circuit and return projective-measurement counts.

        Args:
            native_qc: Qiskit QuantumCircuit with no free parameters.
            shots:     number of samples.

        Returns:
            Dict mapping bitstring (qubit 0 leftmost) → count, as plain str/int.
        """
        import tempfile

        import qmatchatea as qtea
        import qtealeaves.observables as obs

        observables = obs.TNObservables()
        observables += obs.TNObsProjective(num_shots=shots)
        # qmatchatea writes input/output files; keep them in a private temp
        # dir instead of ./data (would clash between parallel SLURM tasks).
        with tempfile.TemporaryDirectory(prefix="qmatchatea-") as tmp:
            result = qtea.run_simulation(
                native_qc,
                convergence_parameters=self._conv_params,
                observables=observables,
                backend=self._backend,
                io_info=qtea.QCIO(inPATH=f"{tmp}/in/", outPATH=f"{tmp}/out/"),
            )
            return {str(k): int(v) for k, v in result.measures.items()}

    def _to_backend(self, circuit: QCircuit):
        """
        Translates the pure QCircuit IR into a Qiskit QuantumCircuit.
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        native_qc = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        param_map = {}

        for inst in circuit.instructions:
            p_vals = [
                self._resolve_symbolic_param(p, param_map, lambda name: Parameter(name))
                for p in inst.params
            ]

            q_args = inst.qubits

            gate = inst.gate
            if gate == "h":
                native_qc.h(*q_args)
            elif gate == "x":
                native_qc.x(*q_args)
            elif gate == "y":
                native_qc.y(*q_args)
            elif gate == "z":
                native_qc.z(*q_args)
            elif gate == "rx":
                native_qc.rx(p_vals[0], *q_args)
            elif gate == "ry":
                native_qc.ry(p_vals[0], *q_args)
            elif gate == "rz":
                native_qc.rz(p_vals[0], *q_args)
            elif gate == "p":
                native_qc.p(p_vals[0], *q_args)
            elif gate == "cx":
                native_qc.cx(*q_args)
            elif gate == "cp":
                native_qc.cp(p_vals[0], *q_args)
            elif gate == "swap":
                native_qc.swap(*q_args)
            elif gate == "ccx":
                native_qc.ccx(*q_args)
            elif gate == "mcx":
                # Simulator: applied natively, the ancilla hint is not needed.
                controls, target = self._mcx_wires(inst)
                native_qc.mcx(controls, target)
            elif gate == "cswap":
                native_qc.cswap(*q_args)
            elif gate == "barrier":
                native_qc.barrier(*q_args)
            elif gate == "measure":
                native_qc.measure(q_args[0], inst.clbits[0])
            else:
                raise ValueError(f"MatchaRunner: unsupported gate '{gate}'.")

        return native_qc, param_map

    # ------------------------------------------------------------------
    # The Parametric Execution Flow (For VQE/FVQE)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """Compiles a symbolic circuit once for Matcha."""
        flat_circuit = circuit.flatten()
        native_qc, param_map = self._to_backend(flat_circuit)

        return CompiledCircuit(native=native_qc, param_map=param_map)

    def _execute(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """Executes a bound pre-compiled circuit on Matcha Tea."""
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        qiskit_bindings = {
            compiled.param_map[name]: value for name, value in params.items()
        }
        bound_qc = compiled.native.assign_parameters(qiskit_bindings)
        return self._simulate(bound_qc, shots)

    def expectation_value_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], hamiltonian: list
    ) -> float:
        """Estimates expectation value from counts for a compiled circuit."""
        counts = self.execute_compiled(compiled, params, shots=8192)
        return expectation_from_counts(counts, hamiltonian)

    # ------------------------------------------------------------------
    # Standard Execution Flow

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        """Executes a concrete circuit on Matcha Tea."""
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        flat_circuit = self._prepare(circuit)
        native_qc, _ = self._to_backend(flat_circuit)
        return self._simulate(native_qc, shots)

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """Estimates expectation value from counts."""
        counts = self.execute(circuit, shots=8192)
        return expectation_from_counts(counts, hamiltonian)

    @property
    def config(self) -> dict:
        """Runner configuration as a plain dict."""
        return {
            "ansatz": self.ansatz,
            "max_bond_dimension": self.max_bond_dimension,
            "cut_ratio": self.cut_ratio,
            "device": self.device,
        }
