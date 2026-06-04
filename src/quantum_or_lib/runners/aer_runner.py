"""
quantum_or_lib/runners/aer_runner.py

Runner for Qiskit Aer local simulator.

Uses the modern Qiskit API, fully supporting pre-compiled parameterized circuits
for hyper-fast variational algorithms.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.runners._hamiltonian import (
    to_sparse_pauli_op,
    expectation_from_counts,
)
from quantum_or_lib.core.circuit import QCircuit


class AerRunner(BaseRunner):
    """
    Local Qiskit Aer simulator runner.
    """

    def __init__(
        self,
        method: str = "automatic",
        use_shots_for_expval: bool = False,
        seed: int = None,
    ):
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
        self.backend = self._init_backend()

    def _init_backend(self):
        from qiskit_aer import AerSimulator

        kwargs = {"method": self.method}
        if self.seed is not None:
            kwargs["seed_simulator"] = self.seed
        return AerSimulator(**kwargs)

    def _to_backend(self, circuit: QCircuit):
        """
        Translates the pure QCircuit IR into a Qiskit QuantumCircuit.
        Automatically converts string parameters into qiskit.circuit.Parameter.
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        native_qc = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        param_map = {}

        def _resolve_param(p):
            if isinstance(p, str):
                if p not in param_map:
                    param_map[p] = Parameter(p)
                return param_map[p]
                
            if isinstance(p, tuple) and len(p) == 2:
                name, coeff = p
                if name not in param_map:
                    param_map[name] = Parameter(name)
                return param_map[name] * coeff
                
            return p
        

        for inst in circuit.instructions:
            p_vals = [_resolve_param(p) for p in inst.params]
            q_args = inst.qubits
            
            gate = inst.gate
            if gate == "h": native_qc.h(*q_args)
            elif gate == "x": native_qc.x(*q_args)
            elif gate == "y": native_qc.y(*q_args)
            elif gate == "z": native_qc.z(*q_args)
            elif gate == "rx": native_qc.rx(p_vals[0], *q_args)
            elif gate == "ry": native_qc.ry(p_vals[0], *q_args)
            elif gate == "rz": native_qc.rz(p_vals[0], *q_args)
            elif gate == "p": native_qc.p(p_vals[0], *q_args)
            elif gate == "cx": native_qc.cx(*q_args)
            elif gate == "cp": native_qc.cp(p_vals[0], *q_args)
            elif gate == "swap": native_qc.swap(*q_args)
            elif gate == "ccx": native_qc.ccx(*q_args)
            elif gate == "mcx": native_qc.mcx(*q_args)
            elif gate == "cswap": native_qc.cswap(*q_args)
            elif gate == "barrier": native_qc.barrier(*q_args)
            elif gate == "measure": native_qc.measure(q_args[0], inst.clbits[0])

        return native_qc, param_map

    # ------------------------------------------------------------------
    # The Parametric Execution Flow (For VQE/FVQE)
    # ------------------------------------------------------------------

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        from qiskit import transpile
        
        flat_circuit = circuit.flatten()
        
        native_qc, param_map = self._to_backend(flat_circuit)
        
        transpiled_qc = transpile(native_qc, self.backend)
        
        return CompiledCircuit(native=transpiled_qc, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        
        qiskit_bindings = {
            compiled.param_map[name]: value 
            for name, value in params.items()
        }
        
        bound_qc = compiled.native.assign_parameters(qiskit_bindings)
        
        job = self.backend.run(bound_qc, shots=shots)
        raw_counts = job.result().get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()}
    
    def expectation_value_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], hamiltonian: list
    ) -> float:
        if self.use_shots_for_expval:
            counts = self.execute_compiled(compiled, params, shots=8192)
            return expectation_from_counts(counts, hamiltonian)

        from qiskit.primitives import StatevectorEstimator

        qiskit_bindings = {
            compiled.param_map[name]: value 
            for name, value in params.items()
        }
        
        bound_qc = compiled.native.assign_parameters(qiskit_bindings)
        operator = to_sparse_pauli_op(hamiltonian)
        
        estimator = StatevectorEstimator()
        job = estimator.run([(bound_qc, operator)])
        result = job.result()

        return float(result[0].data.evs)

    # ------------------------------------------------------------------
    # Standard Execution Flow (For Grover, etc.)
    # ------------------------------------------------------------------

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        from qiskit import transpile

        flat_circuit = self._prepare(circuit)
        
        native_qc, _ = self._to_backend(flat_circuit)
        
        transpiled = transpile(native_qc, self.backend)
        job = self.backend.run(transpiled, shots=shots)
        
        raw_counts = job.result().get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()} 

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        if self.use_shots_for_expval:
            counts = self.execute(circuit, shots=8192)
            return expectation_from_counts(counts, hamiltonian)

        from qiskit.primitives import StatevectorEstimator
        from qiskit import transpile

        flat_circuit = self._prepare(circuit)
        native_qc, _ = self._to_backend(flat_circuit)
        transpiled = transpile(native_qc, self.backend)

        operator = to_sparse_pauli_op(hamiltonian)
        
        estimator = StatevectorEstimator()
        job = estimator.run([(transpiled, operator)])
        result = job.result()

        return float(result[0].data.evs)