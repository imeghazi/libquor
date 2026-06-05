"""
quantum_or_lib/runners/pennylane_runner.py

Runner for Xanadu's PennyLane framework.

PennyLane operates functionally (QNodes) rather than iteratively.
This runner dynamically generates Python functions from the QCircuit IR.

By default, it uses 'lightning.qubit', PennyLane's hyper-fast C++ statevector simulator.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.core.circuit import QCircuit


class PennyLaneRunner(BaseRunner):
    """
    PennyLane execution backend.
    """

    def __init__(self, device_name: str = "lightning.qubit"):
        """
        Args:
            device_name: Name of the PennyLane device.
                         'lightning.qubit' (fast C++ simulator) is strongly recommended.
                         'default.qubit' is the pure Python fallback.
        """
        try:
            import pennylane as qml
        except ImportError:
            raise ImportError(
                "PennyLane is required. Install it with: pip install pennylane PennyLane-Lightning"
            )

        self.device_name = device_name

    def _to_backend(self, circuit: QCircuit):
        """
        Instead of returning a circuit object, PennyLane requires a function.
        We dynamically build a closure that applies the QCircuit instructions.
        """
        import pennylane as qml

        symbolic_params = list(circuit.parameters())

        def apply_gates(kwargs_params: dict):
            for inst in circuit.instructions:
                gate = inst.gate
                
                if gate in ["measure", "barrier"]:
                    continue
                
                q_args = inst.qubits
                
                p_vals = [
                    self._resolve_numeric_param(p, kwargs_params) 
                    for p in inst.params
                ]
                
                if gate == "h": qml.Hadamard(wires=q_args[0])
                elif gate == "x": qml.PauliX(wires=q_args[0])
                elif gate == "y": qml.PauliY(wires=q_args[0])
                elif gate == "z": qml.PauliZ(wires=q_args[0])
                elif gate == "rx": qml.RX(p_vals[0], wires=q_args[0])
                elif gate == "ry": qml.RY(p_vals[0], wires=q_args[0])
                elif gate == "rz": qml.RZ(p_vals[0], wires=q_args[0])
                elif gate == "p": qml.PhaseShift(p_vals[0], wires=q_args[0])
                elif gate == "cx": qml.CNOT(wires=q_args)
                elif gate == "cp": qml.ControlledPhaseShift(p_vals[0], wires=q_args)
                elif gate == "swap": qml.SWAP(wires=q_args)
                elif gate == "ccx": qml.Toffoli(wires=q_args)
                elif gate == "mcx": qml.MultiControlledX(wires=q_args)
                elif gate == "cswap": qml.CSWAP(wires=q_args)

        return apply_gates, symbolic_params

    # ------------------------------------------------------------------
    # The Parametric Execution Flow (For FVQE/QAOA)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Extracts the operation function and identifies measured wires.
        """
        flat_circuit = circuit.flatten()
        apply_gates, param_names = self._to_backend(flat_circuit)

        measured_wires = [
            inst.qubits[0] 
            for inst in flat_circuit.instructions 
            if inst.gate == "measure"
        ]
        
        if not measured_wires:
            measured_wires = list(range(flat_circuit.num_qubits))

        native_obj = {
            "apply_gates": apply_gates,
            "measured_wires": measured_wires,
            "num_qubits": flat_circuit.num_qubits
        }
        
        param_map = {name: name for name in param_names}
        
        return CompiledCircuit(native=native_obj, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """
        Creates the QNode on the fly and executes it with bound parameters.
        """
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        import pennylane as qml
        native = compiled.native

        dev = qml.device(self.device_name, wires=native["num_qubits"])

        @qml.qnode(dev, shots=shots)
        def qnode(kwargs_params):
            native["apply_gates"](kwargs_params)
            return qml.counts(wires=native["measured_wires"])

        raw_counts = qnode(params)

        counts = {}
        for bit_key, count_val in raw_counts.items():
            if isinstance(bit_key, tuple) or isinstance(bit_key, list):
                k_str = "".join(str(int(i)) for i in bit_key)
            else:
                k_str = str(bit_key)
            counts[k_str] = int(count_val)

        return counts
    
    def expectation_value_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], hamiltonian: list
    ) -> float:
        """
        Computes analytical expectation value using PennyLane's Hamiltonian object
        on a pre-compiled circuit.
        """

        import pennylane as qml
        
        native = compiled.native
        coeffs = []
        observables = []
        
        for coef, pauli_str in hamiltonian:
            coeffs.append(coef)
            obs_list = []
            for wire, char in enumerate(pauli_str):
                if char == "X": obs_list.append(qml.PauliX(wire))
                elif char == "Y": obs_list.append(qml.PauliY(wire))
                elif char == "Z": obs_list.append(qml.PauliZ(wire))
                
            if not obs_list:
                obs_list.append(qml.Identity(0))
                
            term_obs = qml.prod(*obs_list) if len(obs_list) > 1 else obs_list[0]
            observables.append(term_obs)

        H = qml.Hamiltonian(coeffs, observables)
        dev = qml.device(self.device_name, wires=native["num_qubits"], shots=None)

        @qml.qnode(dev)
        def expval_qnode(kwargs_params):
            native["apply_gates"](kwargs_params)
            return qml.expval(H)

        return float(expval_qnode(params))

    # ------------------------------------------------------------------
    # Standard Execution Flow

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        flat_circuit = self._prepare(circuit)
        
        compiled = self.compile(flat_circuit)
        return self.execute_compiled(compiled, params={}, shots=shots)

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Computes analytical expectation value using PennyLane's Hamiltonian object.
        """
        import pennylane as qml

        flat_circuit = self._prepare(circuit)
        apply_gates, _ = self._to_backend(flat_circuit)

        coeffs = []
        observables = []
        
        for coef, pauli_str in hamiltonian:
            coeffs.append(coef)
            obs_list = []
            
            for wire, char in enumerate(pauli_str):
                if char == "X": obs_list.append(qml.PauliX(wire))
                elif char == "Y": obs_list.append(qml.PauliY(wire))
                elif char == "Z": obs_list.append(qml.PauliZ(wire))
                
            if not obs_list:
                obs_list.append(qml.Identity(0))
                
            term_obs = qml.operation.Tensor(*obs_list) if len(obs_list) > 1 else obs_list[0]
            observables.append(term_obs)

        H = qml.Hamiltonian(coeffs, observables)

        dev = qml.device(self.device_name, wires=circuit.num_qubits, shots=None)

        @qml.qnode(dev)
        def expval_qnode():
            apply_gates({})
            return qml.expval(H)

        return float(expval_qnode())