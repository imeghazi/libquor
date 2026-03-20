"""
quantum_or_lib/core/circuit.py

Backend-agnostic quantum circuit abstraction.
All angles are in RADIANS (same as Qiskit convention).
The wrapper handles conversion internally per backend.

Supported backends: "pytket" (default), "qiskit"

Gate set (universal, no backend-specific gates):
    h, x, cx, ccx, rz, p, cp, mcx, barrier, measure
"""

import math
from typing import Optional


# ---------------------------------------------------------------------------
# Qubit / Register helpers
# ---------------------------------------------------------------------------


class QuantumRegister:
    """A named register of qubits."""

    def __init__(self, size: int, name: str = "q"):
        self.size = size
        self.name = name
        # Each element is a (register, index) pair used for addressing
        self._qubits = [_Qubit(name, i) for i in range(size)]

    def __getitem__(self, index):
        return self._qubits[index]

    def __iter__(self):
        return iter(self._qubits)

    def __len__(self):
        return self.size


class ClassicalRegister:
    """A named register of classical bits."""

    def __init__(self, size: int, name: str = "c"):
        self.size = size
        self.name = name
        self._bits = [_Bit(name, i) for i in range(size)]

    def __getitem__(self, index):
        return self._bits[index]

    def __iter__(self):
        return iter(self._bits)

    def __len__(self):
        return self.size


class _Qubit:
    """Internal qubit reference (register name + index)."""

    def __init__(self, register: str, index: int):
        self.register = register
        self.index = index

    def __repr__(self):
        return f"{self.register}[{self.index}]"


class _Bit:
    """Internal classical bit reference."""

    def __init__(self, register: str, index: int):
        self.register = register
        self.index = index

    def __repr__(self):
        return f"{self.register}[{self.index}]"


# ---------------------------------------------------------------------------
# Main QCircuit class
# ---------------------------------------------------------------------------


class QCircuit:
    """
    Backend-agnostic quantum circuit.

    Usage:
        qc = QCircuit(backend="pytket")   # default
        qc = QCircuit(backend="qiskit")

    All gate methods accept _Qubit objects (from QuantumRegister)
    or plain integers as qubit indices.
    """

    def __init__(
        self,
        num_qubits: int = 0,
        num_clbits: int = 0,
        backend: str = "pytket",
        name: str = "",
    ):
        self._backend = backend
        self._name = name
        self._num_qubits = num_qubits
        self._num_clbits = num_clbits
        self._circuit = self._init_backend_circuit(num_qubits, num_clbits, name)

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _init_backend_circuit(self, num_qubits, num_clbits, name):
        if self._backend == "pytket":
            from pytket import Circuit

            return Circuit(num_qubits, num_clbits, name=name if name else None)

        elif self._backend == "qiskit":
            from qiskit import QuantumCircuit as QiskitCircuit

            if num_qubits > 0:
                return QiskitCircuit(num_qubits, num_clbits, name=name)
            return QiskitCircuit(name=name)

        else:
            raise ValueError(
                f"Unsupported backend: {self._backend}. Choose 'pytket' or 'qiskit'."
            )

    # ------------------------------------------------------------------
    # Register management
    # ------------------------------------------------------------------

    def add_register(self, *registers):
        """
        Add quantum or classical registers to the circuit.
        Accepts QuantumRegister and ClassicalRegister objects.
        """
        for reg in registers:
            if isinstance(reg, QuantumRegister):
                self._add_quantum_register(reg)
            elif isinstance(reg, ClassicalRegister):
                self._add_classical_register(reg)
            else:
                raise TypeError(
                    f"Expected QuantumRegister or ClassicalRegister, got {type(reg)}"
                )

    def _add_quantum_register(self, reg: QuantumRegister):
        self._num_qubits += reg.size
        if self._backend == "pytket":
            self._circuit.add_q_register(reg.name, reg.size)
        elif self._backend == "qiskit":
            from qiskit import QuantumRegister as QiskitQReg

            self._circuit.add_register(QiskitQReg(reg.size, reg.name))

    def _add_classical_register(self, reg: ClassicalRegister):
        self._num_clbits += reg.size
        if self._backend == "pytket":
            self._circuit.add_c_register(reg.name, reg.size)
        elif self._backend == "qiskit":
            from qiskit import ClassicalRegister as QiskitCReg

            self._circuit.add_register(QiskitCReg(reg.size, reg.name))

    # ------------------------------------------------------------------
    # Qubit index resolution
    # ------------------------------------------------------------------

    def _q(self, qubit) -> int:
        """Resolve a qubit (_Qubit or int) to a backend-specific reference."""
        if isinstance(qubit, int):
            if self._backend == "pytket":
                from pytket.circuit import Qubit as PytketQubit

                return PytketQubit(qubit)
            return qubit

        if isinstance(qubit, _Qubit):
            if self._backend == "pytket":
                from pytket.circuit import Qubit as PytketQubit

                return PytketQubit(qubit.register, qubit.index)
            elif self._backend == "qiskit":
                # Qiskit accepts (register_name, index) or the raw qubit
                return (qubit.register, qubit.index)

        raise TypeError(f"Unsupported qubit type: {type(qubit)}")

    def _b(self, bit) -> int:
        """Resolve a classical bit reference."""
        if isinstance(bit, int):
            if self._backend == "pytket":
                from pytket.circuit import Bit as PytketBit

                return PytketBit(bit)
            return bit

        if isinstance(bit, _Bit):
            if self._backend == "pytket":
                from pytket.circuit import Bit as PytketBit

                return PytketBit(bit.register, bit.index)
            elif self._backend == "qiskit":
                return (bit.register, bit.index)

        raise TypeError(f"Unsupported bit type: {type(bit)}")

    def _rad_to_backend(self, angle_rad: float) -> float:
        """
        Convert radians to the backend's native angle unit.
        - Qiskit: radians (no conversion)
        - pytket: half-turns (angle / π)
          pytket Rz(t) = exp(-i * t * π/2 * Z), matching Qiskit's Rz(θ)=exp(-iθ/2 Z)
          so pytket_t = θ / π
        """
        if self._backend == "pytket":
            return angle_rad / math.pi
        return angle_rad

    # ------------------------------------------------------------------
    # Single-qubit gates
    # ------------------------------------------------------------------

    def h(self, qubit):
        """Hadamard gate."""
        q = self._q(qubit)
        if self._backend == "pytket":
            self._circuit.H(q)
        elif self._backend == "qiskit":
            self._circuit.h(q)

    def x(self, qubit):
        """Pauli-X (NOT) gate."""
        q = self._q(qubit)
        if self._backend == "pytket":
            self._circuit.X(q)
        elif self._backend == "qiskit":
            self._circuit.x(q)

    def y(self, qubit):
        """Pauli-Y gate."""
        q = self._q(qubit)
        if self._backend == "pytket":
            self._circuit.Y(q)
        elif self._backend == "qiskit":
            self._circuit.y(q)

    def z(self, qubit):
        """Pauli-Z gate."""
        q = self._q(qubit)
        if self._backend == "pytket":
            self._circuit.Z(q)
        elif self._backend == "qiskit":
            self._circuit.z(q)

    def rx(self, angle: float, qubit):
        """
        RX rotation gate.
        angle: rotation angle in RADIANS.
        """
        q = self._q(qubit)
        t = self._rad_to_backend(angle)
        if self._backend == "pytket":
            self._circuit.Rx(t, q)
        elif self._backend == "qiskit":
            self._circuit.rx(t, q)

    def ry(self, angle: float, qubit):
        """
        RY rotation gate.
        angle: rotation angle in RADIANS.
        """
        q = self._q(qubit)
        t = self._rad_to_backend(angle)
        if self._backend == "pytket":
            self._circuit.Ry(t, q)
        elif self._backend == "qiskit":
            self._circuit.ry(t, q)

    def rz(self, angle: float, qubit):
        """
        RZ rotation gate.
        angle: rotation angle in RADIANS.
        """
        q = self._q(qubit)
        t = self._rad_to_backend(angle)
        if self._backend == "pytket":
            self._circuit.Rz(t, q)
        elif self._backend == "qiskit":
            self._circuit.rz(t, q)

    def p(self, angle: float, qubit):
        """
        Phase gate P(θ) = [[1, 0], [0, e^iθ]].
        angle in RADIANS.
        """
        q = self._q(qubit)
        t = self._rad_to_backend(angle)
        if self._backend == "pytket":
            # pytket: U1(t) is equivalent to phase gate, angle in half-turns
            self._circuit.U1(t, q)
        elif self._backend == "qiskit":
            self._circuit.p(t, q)

    # ------------------------------------------------------------------
    # Two-qubit gates
    # ------------------------------------------------------------------

    def cx(self, control, target):
        """Controlled-X (CNOT) gate."""
        c, t = self._q(control), self._q(target)
        if self._backend == "pytket":
            self._circuit.CX(c, t)
        elif self._backend == "qiskit":
            self._circuit.cx(c, t)

    def cp(self, angle: float, control, target):
        """
        Controlled-Phase gate.
        angle in RADIANS.
        """
        c, t = self._q(control), self._q(target)
        ang = self._rad_to_backend(angle)
        if self._backend == "pytket":
            self._circuit.CU1(ang, c, t)
        elif self._backend == "qiskit":
            self._circuit.cp(ang, c, t)

    # ------------------------------------------------------------------
    # Three-qubit gates
    # ------------------------------------------------------------------

    def ccx(self, control1, control2, target):
        """Toffoli (CCX) gate."""
        c1 = self._q(control1)
        c2 = self._q(control2)
        t = self._q(target)
        if self._backend == "pytket":
            self._circuit.CCX(c1, c2, t)
        elif self._backend == "qiskit":
            self._circuit.ccx(c1, c2, t)

    # ------------------------------------------------------------------
    # Multi-controlled gates
    # ------------------------------------------------------------------

    def mcx(self, controls: list, target, ancillas: Optional[list] = None):
        """
        Multi-controlled X gate.
        Decomposed internally into cx/ccx — no backend-specific mcx used.
        ancillas: required when len(controls) > 2.
        """
        n = len(controls)
        if n == 0:
            self.x(target)
        elif n == 1:
            self.cx(controls[0], target)
        elif n == 2:
            self.ccx(controls[0], controls[1], target)
        else:
            if ancillas is None or len(ancillas) < n - 2:
                raise ValueError(
                    f"mcx with {n} controls requires at least {n - 2} ancilla qubits."
                )
            # Ladder decomposition using ancillas
            self.ccx(controls[0], controls[1], ancillas[0])
            for i in range(2, n):
                self.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
            self.cx(ancillas[n - 2], target)
            # Uncompute ancillas
            for i in range(n - 1, 1, -1):
                self.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
            self.ccx(controls[0], controls[1], ancillas[0])

    # ------------------------------------------------------------------
    # Barrier and measure
    # ------------------------------------------------------------------

    def barrier(self, *qubits):
        """
        Insert a barrier.
        In pytket barriers are no-ops for simulation but preserved for visualisation.
        """
        if self._backend == "pytket":
            if qubits:
                self._circuit.add_barrier([self._q(q) for q in qubits])
            else:
                self._circuit.add_barrier(list(self._circuit.qubits))
        elif self._backend == "qiskit":
            if qubits:
                self._circuit.barrier(*[self._q(q) for q in qubits])
            else:
                self._circuit.barrier()

    def measure(self, qubits, bits):
        """
        Measure qubits into classical bits.
        Accepts registers (iterable) or single qubit/bit.
        """
        if hasattr(qubits, "__iter__") and not isinstance(qubits, _Qubit):
            for q, b in zip(qubits, bits):
                self._measure_one(q, b)
        else:
            self._measure_one(qubits, bits)

    def _measure_one(self, qubit, bit):
        q = self._q(qubit)
        b = self._b(bit)
        if self._backend == "pytket":
            self._circuit.Measure(q, b)
        elif self._backend == "qiskit":
            self._circuit.measure(q, b)

    # ------------------------------------------------------------------
    # Sub-circuit composition
    # ------------------------------------------------------------------

    def append(
        self, sub_circuit: "QCircuit", qubits: list, clbits: Optional[list] = None
    ):
        """
        Append a sub-circuit onto this circuit at the given qubit positions.
        Both circuits must use the same backend.
        """
        if sub_circuit._backend != self._backend:
            raise ValueError(
                "Cannot append: sub_circuit and parent use different backends."
            )
        if self._backend == "pytket":
            from pytket.circuit import CircBox

            box = CircBox(sub_circuit._circuit)
            self._circuit.add_circbox(box, [self._q(q) for q in qubits])

        elif self._backend == "qiskit":
            inner = sub_circuit._circuit.copy()
            inner.remove_final_measurements(inplace=False)
            inner.data = [
                inst for inst in inner.data if inst.operation.name != "barrier"
            ]
            gate = inner.to_gate(label=sub_circuit._name)
            self._circuit.append(gate, [self._q(q) for q in qubits])

    def as_box(self):
        """Returns this circuit wrapped as a named box for use in a parent circuit."""
        if self._backend == "pytket":
            from pytket.circuit import CircBox

            return CircBox(self._circuit)
        elif self._backend == "qiskit":
            return self._circuit.to_gate(label=self._name)

    def controlled(self, num_controls: int = 1) -> "QCircuit":
        """
        Return a new QCircuit wrapping the controlled version of this circuit.
        """
        if self._backend == "qiskit":
            controlled_gate = self._circuit.to_gate().control(num_controls)
            # Wrap back into a QCircuit so callers can use .append()
            wrapper = QCircuit(backend=self._backend, name=f"C-{self._name}")
            wrapper._circuit = controlled_gate  # raw gate, appendable
            return wrapper
        elif self._backend == "pytket":
            raise NotImplementedError(
                "controlled() is not yet implemented for pytket backend. "
                "Manually construct the controlled unitary or use qiskit backend "
                "for circuits requiring .controlled()."
            )

    def draw(
        self,
        output: str = "text",
        filename: str = None,
        scale: float = 1.0,
    ):
        """
        Draws or prints the circuit.

        Args:
            output:   output format.
                    'text'  — ASCII diagram in terminal (default).
                    'mpl'   — matplotlib figure (qiskit only).
                    'latex' — LaTeX diagram saved to file (qiskit only).
                    'html'  — HTML render (pytket only).
            filename: path to save the output. Required for 'latex' and 'html'.
                    For 'mpl', saves the figure if provided, shows it otherwise.
            scale:    scaling factor for 'mpl' output (default 1.0).

        Returns:
            None. Prints to terminal or saves/shows a figure.

        Raises:
            ValueError: if the output format is not supported by the backend.
        """
        if self._backend == "qiskit":
            if output == "text":
                print(self._circuit.draw(output="text"))
            elif output == "mpl":
                fig = self._circuit.draw(output="mpl", scale=scale)
                if filename:
                    fig.savefig(filename, bbox_inches="tight", dpi=150)
                else:
                    import matplotlib.pyplot as plt

                    plt.show()
            elif output == "latex":
                if not filename:
                    raise ValueError("filename is required for latex output.")
                self._circuit.draw(output="latex", filename=filename)
            else:
                raise ValueError(
                    f"Unsupported output format '{output}' for qiskit backend. "
                    f"Choose from: 'text', 'mpl', 'latex'."
                )

        elif self._backend == "pytket":
            if output == "text":
                for cmd in self._circuit.get_commands():
                    print(cmd)
            elif output == "html":
                if not filename:
                    raise ValueError("filename is required for html output.")
                from pytket.circuit.display import render_circuit_as_html

                render_circuit_as_html(self._circuit, filename)
            else:
                raise ValueError(
                    f"Unsupported output format '{output}' for pytket backend. "
                    f"Choose from: 'text', 'html'."
                )

    # ------------------------------------------------------------------
    # Export / introspection
    # ------------------------------------------------------------------

    def to_qasm(self) -> str:
        """Export circuit to OpenQASM 2.0 string."""
        if self._backend == "qiskit":
            from qiskit import qasm2

            return qasm2.dumps(self._circuit)
        elif self._backend == "pytket":
            from pytket.qasm import circuit_to_qasm_str

            return circuit_to_qasm_str(self._circuit)

    def native(self):
        """Return the raw backend circuit object (QuantumCircuit or pytket Circuit)."""
        return self._circuit

    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def name(self) -> str:
        return self._name

    def __repr__(self):
        return (
            f"QCircuit(backend={self._backend!r}, "
            f"qubits={self._num_qubits}, name={self._name!r})"
        )
