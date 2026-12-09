"""
quantum_or_lib/runners/pennylane_runner.py

Runner for Xanadu's PennyLane framework.

PennyLane operates functionally (QNodes) rather than iteratively.
This runner compiles QCircuit IR into a reusable gate-application closure,
then wraps it in a QNode at execution time with the appropriate device and
measurement type.

By default uses ``lightning.qubit``, PennyLane's high-performance C++ simulator.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.utils.optional import require


class PennyLaneRunner(BaseRunner):
    """
    PennyLane execution backend.

    Compiles QCircuit IR into a reusable gate-application closure that is
    wrapped into a QNode at execution time. This avoids rebuilding the
    function on each call while remaining compatible with PennyLane's
    functional execution model.

    Supports both shot-based sampling and exact expectation values via
    PennyLane's ``Hamiltonian`` observable.

    Args:
        device_name: PennyLane device identifier. Defaults to
                     ``"lightning.qubit"`` (fast C++ statevector simulator).
                     Use ``"default.qubit"`` for the pure-Python fallback.

    Raises:
        ImportError: if ``pennylane`` is not installed.

    Example:
        runner = PennyLaneRunner(device_name="lightning.qubit")
        compiled = runner.compile(circuit)
        counts = runner.execute_compiled(compiled, {"theta": 0.5}, shots=1024)
    """

    def __init__(self, device_name: str = "lightning.qubit"):
        """Check PennyLane is available and store the device name; see the class docstring."""
        require("pennylane", "pennylane", feature="PennyLaneRunner")

        print("Backend: PennyLaneRunner")
        print("==================================")

        self.device_name = device_name

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten the circuit and build a reusable gate-application closure.

        Because PennyLane operates on functions rather than circuit objects,
        compilation produces a Python closure that replays the circuit's gate
        sequence when called. Measurement wires are extracted from explicit
        ``measure`` instructions, or default to all qubits if none are present.

        Args:
            circuit: QCircuit to compile. May contain BoxInstructions.
                     Symbolic parameters are resolved at execution time via
                     ``params`` — no backend-level symbolic support is needed.

        Returns:
            CompiledCircuit where ``native`` is a dict containing:
                - ``"apply_gates"``    – closure ``(params: dict) -> None``
                  that applies all gates to the active PennyLane device.
                - ``"measured_wires"`` – list of wire indices to measure.
                - ``"num_qubits"``     – total qubit count.

            ``param_map`` maps each symbolic parameter name to itself
            (identity map), since PennyLane resolves parameters at call time.
        """
        flat = self._prepare(circuit)
        apply_gates = self._build_gate_closure(flat)

        measured_wires = [
            inst.qubits[0] for inst in flat.instructions if inst.gate == "measure"
        ] or list(range(flat.num_qubits))

        native = {
            "apply_gates": apply_gates,
            "measured_wires": measured_wires,
            "num_qubits": flat.num_qubits,
        }
        param_map = {name: name for name in circuit.parameters()}
        return CompiledCircuit(native=native, param_map=param_map)

    def _execute(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        shots: int,
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit and return shot-based measurement counts.

        Wraps the compiled gate closure in a QNode with ``qml.counts`` as the
        return measurement, then executes it with the given parameters.

        Args:
            compiled: CompiledCircuit produced by :meth:`compile`.
            params:   Symbolic name → float for all unbound parameters.
                      Pass ``{}`` for concrete circuits.
            shots:    Number of times to sample the circuit. Must be > 0.

        Returns:
            Dict mapping bitstring → count.
            Example: ``{'00': 512, '11': 512}``

        Raises:
            ValueError: if ``shots`` <= 0.
        """
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        import pennylane as qml

        native = compiled.native
        dev = qml.device(self.device_name, wires=native["num_qubits"])

        @qml.qnode(dev, shots=shots)
        def qnode(kwargs_params):
            """Replay the gates and return counts on the measured wires."""
            native["apply_gates"](kwargs_params)
            return qml.counts(wires=native["measured_wires"])

        raw_counts = qnode(params)

        counts = {}
        for bit_key, count_val in raw_counts.items():
            if isinstance(bit_key, (tuple, list)):
                k_str = "".join(str(int(i)) for i in bit_key)
            else:
                k_str = str(bit_key)
            counts[k_str] = int(count_val)
        return counts

    def expectation_value_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        hamiltonian: list[tuple[float, str]],
    ) -> float:
        """
        Compute ⟨ψ|H|ψ⟩ analytically using PennyLane's Hamiltonian observable.

        Constructs a ``qml.Hamiltonian`` from the Pauli decomposition and
        evaluates it via ``qml.expval`` on a shots-free device for an exact result.

        Args:
            compiled:    CompiledCircuit produced by :meth:`compile`.
            params:      Symbolic name → float. Pass ``{}`` for concrete circuits.
            hamiltonian: List of ``(coefficient, pauli_str)`` tuples.
                         ``pauli_str`` contains only ``'I'``, ``'X'``, ``'Y'``, ``'Z'``.
                         Example: ``[(0.5, 'ZZI'), (-1.0, 'IXI')]``

        Returns:
            Expectation value as a float.
        """
        import pennylane as qml

        native = compiled.native
        H = self._build_hamiltonian(hamiltonian)
        dev = qml.device(self.device_name, wires=native["num_qubits"], shots=None)

        @qml.qnode(dev)
        def expval_qnode(kwargs_params):
            """Replay the gates and return <H>."""
            native["apply_gates"](kwargs_params)
            return qml.expval(H)

        return float(expval_qnode(params))

    def _build_gate_closure(self, flat_circuit: QCircuit):
        """
        Build a closure that replays the circuit's gate sequence on the active device.

        The closure captures the flat instruction list and resolves symbolic
        parameters at call time via :meth:`_resolve_numeric_param`.

        Args:
            flat_circuit: Flattened, concrete-or-symbolic QCircuit
                          (no BoxInstructions).

        Returns:
            Callable ``(params: dict[str, float]) -> None`` that applies all
            gates to the active PennyLane device when called inside a QNode.
        """
        import pennylane as qml

        instructions = flat_circuit.instructions

        def apply_gates(params: dict):
            """Apply every gate of the captured circuit, resolving parameters from params."""
            for inst in instructions:
                if inst.gate in ("measure", "barrier"):
                    continue

                q_args = inst.qubits
                p_vals = [self._resolve_numeric_param(p, params) for p in inst.params]
                gate = inst.gate

                if gate == "h":
                    qml.Hadamard(wires=q_args[0])
                elif gate == "x":
                    qml.PauliX(wires=q_args[0])
                elif gate == "y":
                    qml.PauliY(wires=q_args[0])
                elif gate == "z":
                    qml.PauliZ(wires=q_args[0])
                elif gate == "rx":
                    qml.RX(p_vals[0], wires=q_args[0])
                elif gate == "ry":
                    qml.RY(p_vals[0], wires=q_args[0])
                elif gate == "rz":
                    qml.RZ(p_vals[0], wires=q_args[0])
                elif gate == "p":
                    qml.PhaseShift(p_vals[0], wires=q_args[0])
                elif gate == "cx":
                    qml.CNOT(wires=q_args)
                elif gate == "cp":
                    qml.ControlledPhaseShift(p_vals[0], wires=q_args)
                elif gate == "swap":
                    qml.SWAP(wires=q_args)
                elif gate == "ccx":
                    qml.Toffoli(wires=q_args)
                elif gate == "mcx":
                    controls, target, ancillas = self._mcx_parts(inst)
                    qml.MultiControlledX(
                        wires=controls + [target], work_wires=ancillas or None
                    )
                elif gate == "cswap":
                    qml.CSWAP(wires=q_args)

        return apply_gates

    def _build_hamiltonian(self, hamiltonian: list[tuple[float, str]]):
        """
        Construct a ``qml.Hamiltonian`` from a Pauli decomposition.

        ``'I'`` terms are mapped to ``qml.Identity`` on wire 0. Multi-qubit
        Pauli terms are combined with ``qml.prod``.

        Args:
            hamiltonian: List of ``(coefficient, pauli_str)`` tuples.

        Returns:
            ``qml.Hamiltonian`` observable ready for use in a QNode.
        """
        import pennylane as qml

        coeffs, observables = [], []
        for coef, pauli_str in hamiltonian:
            obs_list = []
            for wire, char in enumerate(pauli_str):
                if char == "X":
                    obs_list.append(qml.PauliX(wire))
                elif char == "Y":
                    obs_list.append(qml.PauliY(wire))
                elif char == "Z":
                    obs_list.append(qml.PauliZ(wire))

            if not obs_list:
                obs_list.append(qml.Identity(0))

            term_obs = qml.prod(*obs_list) if len(obs_list) > 1 else obs_list[0]
            coeffs.append(coef)
            observables.append(term_obs)

        return qml.Hamiltonian(coeffs, observables)
