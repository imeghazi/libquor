"""
quantum_or_lib/runners/myqlm_runner.py

Runner for Atos/Eviden myQLM framework.

Uses myQLM's local QPUs (PyLinalg by default) to execute circuits and 
compute expectation values. Fully supports parametric compilation for VQE/QAOA.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.core.circuit import QCircuit


class MyQlmRunner(BaseRunner):
    """
    myQLM simulator runner.
    """

    def __init__(self, qpu_name: str = "PyLinalg"):
        """
        Args:
            qpu_name: Name of the myQLM simulator to use.
                      'PyLinalg' is the default exact statevector simulator.
        """
        try:
            import qat.lang.AQASM as qlm
            from qat.qpus import get_default_qpu
        except ImportError:
            raise ImportError(
                "myQLM is required for MyQlmRunner. "
                "Install it with: pip install .[myqlm]"
            )

        self.qpu_name = qpu_name
        self.qpu = self._init_qpu(qpu_name)

    def _init_qpu(self, qpu_name: str):
        import qat.qpus

        if qpu_name == "PyLinalg":
            from qat.qpus import PyLinalg
            return PyLinalg()
        
        from qat.qpus import get_default_qpu
        return get_default_qpu()

    def _to_backend(self, circuit: QCircuit):
        """
        Translates the pure QCircuit IR into a myQLM Circuit.
        Creates variables for symbolic parameters natively.
        """
        import qat.lang.AQASM as qlm

        prog = qlm.Program()
        qreg = prog.qalloc(circuit.num_qubits)
        creg = prog.calloc(circuit.num_clbits) if circuit.num_clbits > 0 else None

        param_map = {}


        for inst in circuit.instructions:
            p_vals = [
                self._resolve_symbolic_param(p, param_map, lambda name: prog.new_var(float, name)) 
                for p in inst.params
            ]
            q_args = [qreg[i] for i in inst.qubits]
            
            gate = inst.gate
            if gate == "h": prog.apply(qlm.H, *q_args)
            elif gate == "x": prog.apply(qlm.X, *q_args)
            elif gate == "y": prog.apply(qlm.Y, *q_args)
            elif gate == "z": prog.apply(qlm.Z, *q_args)
            elif gate == "rx": prog.apply(qlm.RX(p_vals[0]), *q_args)
            elif gate == "ry": prog.apply(qlm.RY(p_vals[0]), *q_args)
            elif gate == "rz": prog.apply(qlm.RZ(p_vals[0]), *q_args)
            elif gate == "p": prog.apply(qlm.PH(p_vals[0]), *q_args)
            elif gate == "cx": prog.apply(qlm.CNOT, *q_args)
            elif gate == "cp": prog.apply(qlm.PH(p_vals[0]).ctrl(), *q_args)
            elif gate == "swap": prog.apply(qlm.SWAP, *q_args)
            elif gate == "ccx": prog.apply(qlm.CCNOT, *q_args)
            # TO DO MCX
            elif gate == "cswap": 
                prog.apply(qlm.SWAP.ctrl(), *q_args)
            elif gate == "measure":
                c_args = [creg[i] for i in inst.clbits]
                prog.measure(q_args, c_args)

        native_circ = prog.to_circ()
        
        return native_circ, param_map

    # ------------------------------------------------------------------
    # The Parametric Execution Flow (For VQE/QAOA)
    
    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Prepares a parametric myQLM circuit.
        """
        flat_circuit = circuit.flatten()
        native_circ, param_map = self._to_backend(flat_circuit)
        
        return CompiledCircuit(native=native_circ, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """
        Binds parameters to the compiled circuit and runs it.
        """
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        bound_circ = compiled.native.bind_variables(params)

        job = bound_circ.to_job(nbshots=shots)
        result = self.qpu.submit(job)

        return self._parse_counts(result, compiled.native.nbqbits)
    
    def expectation_value_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], hamiltonian: list
    ) -> float:
        """
        Computes exact expectation value for a compiled parametric myQLM circuit.
        """
        from qat.core import Observable, Term

        bound_circ = compiled.native.bind_variables(params)

        myqlm_obs = Observable(bound_circ.nbqbits)
        for coef, pauli_str in hamiltonian:
            op_str = ""
            q_indices = []
            for i, char in enumerate(pauli_str):
                if char != "I":
                    op_str += char
                    q_indices.append(i)
            myqlm_obs.add_term(Term(coef, op_str, q_indices))

        job = bound_circ.to_job(job_type="OBS", observable=myqlm_obs)
        result = self.qpu.submit(job)

        return float(result.value)
    
    # ------------------------------------------------------------------
    # Standard Execution Flow

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        flat_circuit = self._prepare(circuit)
        native_circ, _ = self._to_backend(flat_circuit)
        
        job = native_circ.to_job(nbshots=shots)
        result = self.qpu.submit(job)
        
        return self._parse_counts(result, circuit.num_qubits)

    def _parse_counts(self, result, num_qubits) -> dict[str, int]:
        """
        Converts myQLM result samples into standard bitstring counts.
        """
        counts = {}
        for sample in result:
            state_str = str(sample.state).replace("|", "").replace(">", "")
            state_str = state_str.zfill(num_qubits)[::-1]
            counts[state_str] = int(sample.count) if hasattr(sample, 'count') else 1
            
        return counts

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Computes expectation value using myQLM's native Observable features.
        """
        from qat.core import Observable, Term

        flat_circuit = self._prepare(circuit)
        native_circ, _ = self._to_backend(flat_circuit)

        num_qubits = circuit.num_qubits
        myqlm_obs = Observable(num_qubits)

        for coef, pauli_str in hamiltonian:
            op_str = ""
            q_indices = []
            
            for i, char in enumerate(pauli_str):
                if char != "I":
                    op_str += char
                    q_indices.append(i)
            
            myqlm_obs.add_term(Term(coef, op_str, q_indices))

        job = native_circ.to_job(job_type="OBS", observable=myqlm_obs)
        result = self.qpu.submit(job)

        return float(result.value)