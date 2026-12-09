"""
quantum_or_lib/core/circuit.py

Backend-agnostic quantum circuit — pure IR.

Design:
    - Qubits and classical bits are flat integers internally.
    - Registers are metadata used by compilers to reconstruct named registers.
    - All angles are in RADIANS.
    - Angles are floats or Parameter expressions (symbolic, bound at execution
      time). A str "name" or a (name, factor) tuple is accepted and converted
      to Parameter(name) / Parameter(name) * factor.
    - Two instruction types:
        Instruction    — a primitive gate (h, cx, rz, ...)
        BoxInstruction — a named subcircuit block (for display / hierarchical composition)

Gate set (universal, no backend-specific gates):
    Single-qubit : h, x, y, z, rx, ry, rz, p
    Two-qubit    : cx, cp, swap
    Three-qubit  : ccx, cswap
    Multi-ctrl   : mcx  (abstract: each runner implements it, natively or by
                        its own decomposition; ancillas are only a hint)
    Other        : barrier, measure, measure_all
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from quantum_or_lib.core.parameter import Parameter

# ---------------------------------------------------------------------------
# IR primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Instruction:
    """A single primitive gate application."""

    gate: str
    qubits: tuple[int, ...]
    params: tuple[Parameter, ...] = field(default_factory=tuple)
    clbits: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BoxInstruction:
    """
    A named subcircuit treated as a single block.

    Compilers either:
        - Keep it as a box  → renders as one named square in visualisation.
        - Expand it inline  → calls flatten() before compilation.
    """

    name: str
    qubits: tuple[int, ...]
    circuit: QCircuit


@dataclass
class RegisterInfo:
    """Metadata for a named register — used by compilers, not execution."""

    name: str
    start: int
    size: int
    kind: Literal["quantum", "classical"]


# ---------------------------------------------------------------------------
# Angle normalisation
# ---------------------------------------------------------------------------

Angle = float | int | str | tuple | Parameter


def _as_param(angle: Angle) -> float | Parameter:
    """
    Normalise a gate angle to a float or a Parameter.

    Args:
        angle: number, Parameter, symbol name "theta", or (name, factor) tuple.

    Returns:
        float for numbers, Parameter otherwise.

    Raises:
        TypeError: for any other type.
    """
    if isinstance(angle, Parameter):
        return angle
    if isinstance(angle, bool):
        raise TypeError("bool is not a valid angle.")
    if isinstance(angle, (int, float)):
        return float(angle)
    if isinstance(angle, str):
        return Parameter(angle)
    if isinstance(angle, tuple) and len(angle) == 2 and isinstance(angle[0], str):
        return Parameter(angle[0]) * angle[1]
    raise TypeError(f"Unsupported angle type: {type(angle).__name__}.")


# ---------------------------------------------------------------------------
# QCircuit
# ---------------------------------------------------------------------------


class QCircuit:
    """
    Backend-agnostic quantum circuit (pure IR).

    Usage:
        qc = QCircuit(name="MyCircuit")
        q  = qc.add_register("q", 3)       # returns range(0, 3)
        anc = qc.add_register("anc", 1)    # returns range(3, 4)
        c  = qc.add_register("c", 3, kind="classical")

        qc.h(q[0])
        qc.cx(q[0], q[1])
        qc.ry(Parameter("theta_0"), q[2])  # symbolic parameter ("theta_0" also works)
        qc.measure_all(q, c)

        bound = qc.bind({"theta_0": 0.785})  # returns new circuit, concrete params
    """

    def __init__(
        self,
        num_qubits: int = 0,
        num_clbits: int = 0,
        name: str = "",
    ):
        """
        Args:
            num_qubits: Auto-creates a default quantum register "q" if > 0.
            num_clbits: Auto-creates a default classical register "c" if > 0.
            name:       Optional name for the circuit.
            **kwargs:   Swallows legacy arguments like `backend=` to prevent crashes.
        """
        self.name = name
        self._instructions: list[Instruction | BoxInstruction] = []
        self._registers: list[RegisterInfo] = []
        self._num_qubits = 0
        self._num_clbits = 0

        # Create default registers if numbers are provided directly
        if num_qubits > 0:
            self.add_register("q", num_qubits, kind="quantum")

        if num_clbits > 0:
            self.add_register("c", num_clbits, kind="classical")

    # ------------------------------------------------------------------
    # Register management
    # ------------------------------------------------------------------

    def add_register(
        self,
        name: str,
        size: int,
        kind: Literal["quantum", "classical"] = "quantum",
    ) -> range:
        """
        Add a named register. Returns a range of flat indices for addressing.

        Args:
            name: register name (used by compilers and display).
            size: number of qubits / bits.
            kind: "quantum" (default) or "classical".

        Returns:
            range of flat integer indices.

        Example:
            q   = qc.add_register("q", 3)       # range(0, 3)
            anc = qc.add_register("anc", 2)     # range(3, 5)
            qc.cx(q[0], anc[1])                 # indices 0 and 4
        """
        if kind == "quantum":
            start = self._num_qubits
            self._num_qubits += size
        else:
            start = self._num_clbits
            self._num_clbits += size

        self._registers.append(RegisterInfo(name, start, size, kind))
        return range(start, start + size)

    # ------------------------------------------------------------------
    # Single-qubit gates
    # ------------------------------------------------------------------

    def h(self, qubit: int):
        """Hadamard gate."""
        self._instructions.append(Instruction("h", (qubit,)))

    def x(self, qubit: int):
        """Pauli-X (NOT) gate."""
        self._instructions.append(Instruction("x", (qubit,)))

    def y(self, qubit: int):
        """Pauli-Y gate."""
        self._instructions.append(Instruction("y", (qubit,)))

    def z(self, qubit: int):
        """Pauli-Z gate."""
        self._instructions.append(Instruction("z", (qubit,)))

    def rx(self, angle: Angle, qubit: int):
        """RX rotation. angle in RADIANS, or symbolic (Parameter / name)."""
        self._instructions.append(Instruction("rx", (qubit,), (_as_param(angle),)))

    def ry(self, angle: Angle, qubit: int):
        """RY rotation. angle in RADIANS, or symbolic (Parameter / name)."""
        self._instructions.append(Instruction("ry", (qubit,), (_as_param(angle),)))

    def rz(self, angle: Angle, qubit: int):
        """RZ rotation. angle in RADIANS, or symbolic (Parameter / name)."""
        self._instructions.append(Instruction("rz", (qubit,), (_as_param(angle),)))

    def p(self, angle: Angle, qubit: int):
        """Phase gate P(θ) = diag(1, e^iθ). angle in RADIANS, or symbolic (Parameter / name)."""
        self._instructions.append(Instruction("p", (qubit,), (_as_param(angle),)))

    # ------------------------------------------------------------------
    # Two-qubit gates
    # ------------------------------------------------------------------

    def cx(self, control: int, target: int):
        """Controlled-X (CNOT) gate."""
        self._instructions.append(Instruction("cx", (control, target)))

    def cp(self, angle: Angle, control: int, target: int):
        """Controlled-Phase gate. angle in RADIANS, or symbolic (Parameter / name)."""
        self._instructions.append(Instruction("cp", (control, target), (_as_param(angle),)))

    def swap(self, a: int, b: int):
        """SWAP gate."""
        self._instructions.append(Instruction("swap", (a, b)))

    # ------------------------------------------------------------------
    # Three-qubit gates
    # ------------------------------------------------------------------

    def ccx(self, control1: int, control2: int, target: int):
        """Toffoli (CCX) gate."""
        self._instructions.append(Instruction("ccx", (control1, control2, target)))

    def cswap(self, control: int, a: int, b: int):
        """Controlled-SWAP (Fredkin) gate."""
        self._instructions.append(Instruction("cswap", (control, a, b)))

    # ------------------------------------------------------------------
    # Multi-controlled X  (abstract — the runner decides how to apply it)
    # ------------------------------------------------------------------

    def mcx(self, controls: list[int], target: int, ancillas: list[int] | None = None):
        """
        Multi-controlled X gate: flips target iff every control is |1⟩.

        The IR keeps it as a single abstract gate; each runner decides how to
        apply it. Simulators apply it natively (no decomposition, no ancilla);
        runners that must decompose it (hardware) may use the ancillas to get a
        shorter circuit (e.g. Qiskit's v-chain needs len(controls) - 2).

        Args:
            controls: control qubit indices (none: recorded as a plain X).
            target:   target qubit index.
            ancillas: optional hint: qubits guaranteed to be |0⟩ before and
                      restored to |0⟩ after the gate, that a runner may borrow
                      for its decomposition. Never required.

        Raises:
            ValueError: if a qubit appears twice among controls, target and
                        ancillas.

        Stored as Instruction("mcx", controls + (target,) + ancillas,
        params=(len(controls),)); runners read it with BaseRunner._mcx_parts.
        """
        controls = tuple(controls)
        ancillas = tuple(ancillas) if ancillas else ()
        all_qubits = controls + (target,) + ancillas
        if len(set(all_qubits)) != len(all_qubits):
            raise ValueError(
                f"mcx: controls {list(controls)}, target {target} and ancillas "
                f"{list(ancillas)} must be distinct qubits."
            )
        if not controls:  # plain X: every runner has it as a 1-qubit gate
            self._instructions.append(Instruction("x", (target,)))
            return
        self._instructions.append(
            Instruction("mcx", all_qubits, params=(len(controls),))
        )

    # ------------------------------------------------------------------
    # Barrier and measure
    # ------------------------------------------------------------------

    def barrier(self, *qubits: int):
        """
        Insert a barrier across qubits.
        No-op for simulation; preserved for visualisation and compilation hints.
        Defaults to all qubits if none specified.
        """
        targets = qubits if qubits else tuple(range(self._num_qubits))
        self._instructions.append(Instruction("barrier", targets))

    def measure(self, qubit: int, clbit: int):
        """
        Measure a single qubit into a classical bit.

        Raises:
            ValueError: if the qubit or classical bit index is out of range
                        (see ensure_clbits to allocate classical bits).
        """
        if not 0 <= qubit < self._num_qubits:
            raise ValueError(
                f"Qubit index {qubit} out of range (circuit has {self._num_qubits} qubits)."
            )
        if not 0 <= clbit < self._num_clbits:
            raise ValueError(
                f"Classical bit index {clbit} out of range "
                f"(circuit has {self._num_clbits} clbits)."
            )
        self._instructions.append(Instruction("measure", (qubit,), (), (clbit,)))

    def ensure_clbits(self, n: int) -> None:
        """
        Grow the classical register to at least n bits (never shrinks).

        Used by algorithms before measuring, so state preparations do not
        need to allocate classical bits themselves.

        Args:
            n: minimum number of classical bits.
        """
        self._num_clbits = max(self._num_clbits, n)

    def measure_all(
        self,
        qubits: range | list[int] | None = None,
        clbits: range | list[int] | None = None,
    ):
        """
        Measure a set of qubits into classical bits (1-to-1 mapping).

        Args:
            qubits: qubit indices to measure. Defaults to all qubits.
            clbits: classical bit indices. Defaults to matching flat indices.

        Raises:
            ValueError: if lengths do not match or not enough classical bits.
        """
        qs = list(qubits) if qubits is not None else list(range(self._num_qubits))
        bs = list(clbits) if clbits is not None else list(range(len(qs)))

        if len(qs) != len(bs):
            raise ValueError(
                f"measure_all: {len(qs)} qubits but {len(bs)} classical bits."
            )
        if bs and max(bs) >= self._num_clbits:
            raise ValueError(
                f"Classical bit index {max(bs)} out of range (circuit has {self._num_clbits} clbits)."
            )
        for q, b in zip(qs, bs):
            self.measure(q, b)

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def append(self, subcircuit: "QCircuit", qubits: list[int], unbox: bool = False):
        """
        Append a subcircuit onto this circuit.

        Args:
            subcircuit: the circuit to append.
            qubits:     parent qubit indices the subcircuit maps onto.

        Raises:
            ValueError: if len(qubits) != subcircuit.num_qubits.
        """
        if len(qubits) != subcircuit._num_qubits:
            raise ValueError(
                f"append: expected {subcircuit._num_qubits} qubits, got {len(qubits)}."
            )
        self._instructions.append(
            BoxInstruction(subcircuit.name, tuple(qubits), subcircuit)
        )

    # ------------------------------------------------------------------
    # Symbolic parameters
    # ------------------------------------------------------------------

    def parameters(self) -> set[str]:
        """
        Return the set of all symbolic parameter names in this circuit.
        Recursively includes parameters inside BoxInstructions.
        """
        params = set()
        for inst in self._instructions:
            if isinstance(inst, BoxInstruction):
                params |= inst.circuit.parameters()
            else:
                for p in inst.params:
                    if isinstance(p, Parameter):
                        params |= p.symbols()
        return params

    def bind(self, values: dict[str, float]) -> "QCircuit":
        """
        Return a new QCircuit with symbolic parameters replaced by concrete values.
        Does not modify this circuit.

        Args:
            values: mapping of parameter name → float value.

        Returns:
            New QCircuit with all matching parameters substituted.

        Example:
            bound = qc.bind({"theta_0": 0.785, "phi_1": 1.57})
        """
        bound = QCircuit(name=self.name)
        bound._num_qubits = self._num_qubits
        bound._num_clbits = self._num_clbits
        bound._registers = list(self._registers)

        def _sub(p):
            """Bind a Parameter (partially if some symbols are missing); floats become plain floats."""
            if not isinstance(p, Parameter):
                return p
            b = p.bind(values)
            return float(b) if b.is_concrete() else b

        for inst in self._instructions:
            if isinstance(inst, BoxInstruction):
                bound._instructions.append(
                    BoxInstruction(inst.name, inst.qubits, inst.circuit.bind(values))
                )
            else:
                bound._instructions.append(
                    Instruction(
                        inst.gate,
                        inst.qubits,
                        tuple(_sub(p) for p in inst.params),
                        inst.clbits,
                    )
                )
        return bound

    def is_concrete(self) -> bool:
        """Return True if the circuit has no symbolic parameters."""
        return len(self.parameters()) == 0

    # ------------------------------------------------------------------
    # Flattening  (for compilation)
    # ------------------------------------------------------------------

    def flatten(self) -> "QCircuit":
        """
        Return a new QCircuit with all BoxInstructions expanded into primitive gates.
        Used by compilers before sending to a backend.

        Returns:
            New QCircuit containing only Instruction objects.
        """
        flat = QCircuit(name=self.name)
        flat._num_qubits = self._num_qubits
        flat._num_clbits = self._num_clbits
        flat._registers = list(self._registers)

        for inst in self._instructions:
            if isinstance(inst, BoxInstruction):
                # Map the subcircuit's local qubit i onto parent qubit qubits[i];
                # clbits are shared with the parent unchanged.
                mapping = inst.qubits
                for sub in inst.circuit.flatten()._instructions:
                    flat._instructions.append(
                        Instruction(
                            sub.gate,
                            tuple(mapping[q] for q in sub.qubits),
                            sub.params,
                            sub.clbits,
                        )
                    )
            else:
                flat._instructions.append(inst)

        return flat

    # Gates equal to their own inverse, and rotations inverted by negating
    # their angle.
    _SELF_INVERSE = frozenset(
        {"h", "x", "y", "z", "cx", "ccx", "mcx", "swap", "cswap", "barrier"}
    )
    _ROTATIONS = frozenset({"rx", "ry", "rz", "p", "cp"})

    def inverse(self, name: str | None = None) -> "QCircuit":
        """
        Return the inverse circuit (gates in reverse order, each inverted).

        Typical use: compute / uncompute in oracles,
            qc.append(compute, qubits)
            qc.mcx(flags, out)
            qc.append(compute.inverse(), qubits)

        Args:
            name: name of the inverse circuit. Default: "<name>_dg".

        Returns:
            New flat QCircuit (BoxInstructions are expanded).

        Raises:
            ValueError: if the circuit contains a measurement.
        """
        flat = self.flatten()
        inv = QCircuit(name=name if name is not None else f"{self.name}_dg")
        inv._num_qubits = self._num_qubits
        inv._num_clbits = self._num_clbits
        inv._registers = list(self._registers)
        for inst in reversed(flat._instructions):
            if inst.gate in self._SELF_INVERSE:
                inv._instructions.append(inst)
            elif inst.gate in self._ROTATIONS:
                inv._instructions.append(
                    Instruction(inst.gate, inst.qubits, tuple(-p for p in inst.params), inst.clbits)
                )
            else:
                raise ValueError(f"inverse: gate {inst.gate!r} cannot be inverted.")
        return inv

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def num_qubits(self) -> int:
        """Total number of qubits."""
        return self._num_qubits

    @property
    def num_clbits(self) -> int:
        """Total number of classical bits."""
        return self._num_clbits

    @property
    def instructions(self) -> list[Instruction | BoxInstruction]:
        """Read-only view of the instruction list."""
        return list(self._instructions)

    @property
    def registers(self) -> list[RegisterInfo]:
        """Read-only view of register metadata."""
        return list(self._registers)

    def depth(self) -> int:
        """
        Returns the circuit depth (longest gate path), counting each instruction as 1.
        BoxInstructions are counted as their own flattened depth.
        """
        if not self._instructions:
            return 0
        qubit_depth = [0] * self._num_qubits
        for inst in self._instructions:
            if isinstance(inst, BoxInstruction):
                sub_depth = inst.circuit.depth()
                d = max((qubit_depth[q] for q in inst.qubits), default=0) + sub_depth
            else:
                d = max((qubit_depth[q] for q in inst.qubits), default=0) + 1
            for q in inst.qubits:
                qubit_depth[q] = d
        return max(qubit_depth)

    def __len__(self) -> int:
        """Number of instructions (boxes count as 1)."""
        return len(self._instructions)

    def __repr__(self) -> str:
        """Short summary: name, qubit/clbit counts, instruction count, free parameters."""
        param_info = f", params={self.parameters()}" if self.parameters() else ""
        return (
            f"QCircuit(name={self.name!r}, "
            f"qubits={self._num_qubits}, "
            f"clbits={self._num_clbits}, "
            f"instructions={len(self._instructions)}"
            f"{param_info})"
        )
