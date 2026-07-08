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
        device: str = "/CPU:1",
    ):
        raise NotImplementedError(
            "MatchaRunner is not supported cause of internal issue for now "
            "(upstream QMatchaTea incompatibility with Qiskit 1.0+)."
        )

        try:
            from qmatchatea import QCConvergenceParameters
        except ImportError:
            raise ImportError(
                "qmatchatea is required for MatchaRunner. "
                "Install it with: pip install .[matcha]"
            )
        print("Backend: MatchRunner")
        print("==================================")

        self.ansatz = ansatz
        self.max_bond_dimension = max_bond_dimension
        self.cut_ratio = cut_ratio
        self.device = device
        self._conv_params = self._init_convergence_params()

    def _init_convergence_params(self):
        from qmatchatea import QCConvergenceParameters

        return QCConvergenceParameters(
            max_bond_dimension=self.max_bond_dimension,
            cut_ratio=self.cut_ratio,
        )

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
            # TO DO MCX
            elif gate == "cswap":
                native_qc.cswap(*q_args)
            elif gate == "barrier":
                native_qc.barrier(*q_args)
            elif gate == "measure":
                native_qc.measure(q_args[0], inst.clbits[0])

        return native_qc, param_map

    # ------------------------------------------------------------------
    # The Parametric Execution Flow (For VQE/FVQE)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """Compiles a symbolic circuit once for Matcha."""
        flat_circuit = circuit.flatten()
        native_qc, param_map = self._to_backend(flat_circuit)

        return CompiledCircuit(native=native_qc, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """Executes a bound pre-compiled circuit on Matcha Tea."""
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        import qmatchatea as qtea
        import qtealeaves.observables as obs

        # Bind parameters
        qiskit_bindings = {
            compiled.param_map[name]: value for name, value in params.items()
        }
        bound_qc = compiled.native.assign_parameters(qiskit_bindings)

        # Setup Observables
        observables = obs.TNObservables()
        observables += obs.TNObsProjective(num_shots=shots)

        result = qtea.run_simulation(
            bound_qc,
            convergence_parameters=self._conv_params,
            observables=observables,
        )

        return result.measures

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

        import qmatchatea as qtea
        import qtealeaves.observables as obs

        flat_circuit = self._prepare(circuit)
        native_qc, _ = self._to_backend(flat_circuit)

        observables = obs.TNObservables()
        observables += obs.TNObsProjective(num_shots=shots)

        result = qtea.run_simulation(
            native_qc,
            convergence_parameters=self._conv_params,
            observables=observables,
        )

        return result.measures

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """Estimates expectation value from counts."""
        counts = self.execute(circuit, shots=8192)
        return expectation_from_counts(counts, hamiltonian)

    @property
    def config(self) -> dict:
        return {
            "ansatz": self.ansatz,
            "max_bond_dimension": self.max_bond_dimension,
            "cut_ratio": self.cut_ratio,
            "device": self.device,
        }
