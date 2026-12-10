"""
quantum_or_lib/runners/_base.py

Abstract base class for all runners.

Execution model:
    Every runner follows a single two-step path:

        compiled = runner.compile(circuit)
        counts   = runner.execute_compiled(compiled, params, shots)
        exp_val  = runner.expectation_value_compiled(compiled, params, hamiltonian)

    The convenience methods execute() and expectation_value() are final —
    they simply call compile() then the compiled variant with empty params.
    Runners must never override them.

execute_compiled accepts one parameter dict or a list of them (several
points of the same circuit, e.g. FVQE's parameter-shift points):

    counts      = runner.execute_compiled(compiled, params, shots)          # Counts
    counts_list = runner.execute_compiled(compiled, [p1, p2, ...], shots)   # list[Counts]

A list gives exactly what one call per point would give, in order. By
default the points run one after the other; a runner that can run several
at once overrides _execute_points (NumpyFastRunner: one vectorized draw for
product-state circuits). See docs/guides/runners.md.

Subclasses must implement:
    compile(circuit)                              -> CompiledCircuit
    _execute(compiled, params, shots)             -> dict[str, int]  (one point)
    expectation_value_compiled(compiled, params, hamiltonian) -> float
and may override:
    _execute_points(compiled, params_list, shots) -> list[Counts]
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, final

import numpy as np

from quantum_or_lib.core.circuit import QCircuit


@dataclass
class CompiledCircuit:
    """
    A pre-compiled circuit ready for repeated execution with different parameters.

    Attributes:
        native:        backend-specific circuit object (flat and concrete).
        param_map:     symbolic name → backend parameter object.
                       Empty dict if the circuit has no symbolic parameters.
        clbit_sources: for a backend that samples every qubit (numpy, myQLM,
                       Matcha, PennyLane): clbit_sources(flat circuit), the
                       qubit measured into each classical bit; execute_compiled
                       then keys the counts by classical bit. None: the
                       backend's keys are already the counts keys.
    """

    native: Any
    param_map: dict[str, Any] = field(default_factory=dict)
    clbit_sources: np.ndarray | None = None


def clbit_sources(flat: QCircuit) -> np.ndarray | None:
    """
    The qubit measured into each classical bit of a flat circuit (-1: none),
    or None when outcomes over every qubit (qubit 0 leftmost) are already
    the counts keys: nothing measured, or every qubit q measured into clbit q.
    """
    measures = [inst for inst in flat.instructions if inst.gate == "measure"]
    if not measures:
        return None
    sources = np.full(flat.num_clbits, -1, dtype=np.int64)
    for inst in measures:
        sources[inst.clbits[0]] = inst.qubits[0]
    if len(sources) == flat.num_qubits and (sources == np.arange(flat.num_qubits)).all():
        return None
    return sources


class Counts(Mapping[str, int]):
    """
    Outcomes of one circuit execution, as returned by execute_compiled.

    Stored in the form the runner produced, either {bitstring: occurrences}
    or a bit array with the occurrences; the other form is built on first
    access, then cached. Both forms list the outcomes in the same order.

    Read it as a mapping {bitstring: occurrences} (read-only: counts[b],
    keys(), items(), ==, ...) or through the array views, the same for
    every runner:
        bits: (len, n_bits) uint8, bits[u, j] = character j of the u-th
              bitstring. Lets a problem decode the outcomes without
              parsing the strings (FVQEMixin.costs_from_bits).
        occ:  (len,) int64, occurrences of each outcome.
    to_dict() gives a plain dict (e.g. for JSON).
    """

    __slots__ = ("_dict", "_bits", "_occ")

    def __init__(
        self,
        counts: Mapping[str, int] | None = None,
        *,
        bits: np.ndarray | None = None,
        occ: np.ndarray | None = None,
    ):
        if (bits is None) != (occ is None):
            raise ValueError("Counts: give bits and occ together.")
        if bits is not None:
            if counts is not None:
                raise ValueError("Counts: give either counts or (bits, occ), not both.")
            if len(bits) != len(occ):
                raise ValueError(f"Counts: {len(bits)} rows of bits but {len(occ)} occurrences.")
            self._dict = None
        else:
            self._dict = dict(counts) if counts is not None else {}
        self._bits, self._occ = bits, occ

    @property
    def bits(self) -> np.ndarray:
        if self._bits is None:
            keys = list(self._dict)
            width = len(keys[0]) if keys else 0
            raw = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8)
            self._bits = (raw.reshape(len(keys), width) - ord("0")).astype(np.uint8)
        return self._bits

    @property
    def occ(self) -> np.ndarray:
        if self._occ is None:
            self._occ = np.fromiter(self._dict.values(), dtype=np.int64, count=len(self._dict))
        return self._occ

    def to_dict(self) -> dict[str, int]:
        """A plain dict {bitstring: occurrences} (a new one at each call)."""
        return dict(self._mapping())

    def _mapping(self) -> dict[str, int]:
        if self._dict is None:
            self._dict = dict(zip(bitstrings(self._bits), self._occ.tolist()))
        return self._dict

    def __getitem__(self, key: str) -> int:
        return self._mapping()[key]

    def __iter__(self):
        return iter(self._mapping())

    def __len__(self) -> int:
        return len(self._occ) if self._dict is None else len(self._dict)

    def __repr__(self) -> str:
        return f"Counts({self._mapping()!r})"


def bitstrings(bits: np.ndarray) -> list[str]:
    """
    Rows of a (N, n_bits) bit array as '0'/'1' strings, in order: one
    decode of the whole array, then one slice per row (much faster than one
    conversion per row).
    """
    if len(bits) == 0:
        return []
    width = bits.shape[1]
    text = (np.asarray(bits, dtype=np.uint8) + ord("0")).tobytes().decode("ascii")
    return [text[i : i + width] for i in range(0, len(text), width)]


class BaseRunner(ABC):
    """
    Contract every runner must satisfy.

    Runners translate QCircuit (pure IR) into a backend-native format,
    execute it, and compute expectation values.
    All backend-specific code lives exclusively in runners.
    """

    @abstractmethod
    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Validate, flatten, and translate a circuit into backend-native form.

        This is the single preparation point for all execution paths.
        Implementations must call _prepare() first to get a flat concrete
        circuit, then translate it to their backend format.

        Args:
            circuit: QCircuit, may contain BoxInstructions and symbolic parameters
                     (symbolic parameters are allowed — they get baked into param_map).

        Returns:
            CompiledCircuit holding the backend-native circuit and parameter map.

        Raises:
            ValueError: if circuit.num_qubits exceeds the runner's limit.
        """
        pass

    @final
    def execute_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float] | list[dict[str, float]],
        shots: int,
    ) -> Counts | list[Counts]:
        """
        Execute a pre-compiled circuit with concrete parameter values, at one
        point or at several.

        A list of parameter dicts gives exactly what one call per dict would
        give, in order: same samples, each Counts in the same key order.
        Whether the points run one by one or together is the runner's choice
        (_execute_points); the result is the same.

        Args:
            compiled: CompiledCircuit produced by compile().
            params:   symbolic name → float for all unbound parameters
                      ({} for concrete circuits), or a list of such dicts.
            shots:    number of times to sample (per point).

        Returns:
            Counts {bitstring: count}, e.g. {'00': 512, '11': 512}, or a list
            of Counts, one per parameter dict.

        Raises:
            ValueError: if shots <= 0.
            ValueError: if a required parameter is missing from params.
        """
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")
        single = isinstance(params, dict)
        results = self._execute_points(compiled, [params] if single else list(params), shots)
        if compiled.clbit_sources is not None:
            results = [counts_by_clbit(Counts(c) if not isinstance(c, Counts) else c,
                                       compiled.clbit_sources)
                       for c in results]
        return results[0] if single else results

    def _execute_points(
        self, compiled: CompiledCircuit, params_list: list[dict[str, float]], shots: int
    ) -> list[Counts]:
        """
        execute_compiled at several points. This default runs them one by one
        (_execute); a runner that can run them together overrides it, with
        the same samples in the same order (tests/runners/test_conformance.py).
        """
        return [Counts(self._execute(compiled, params, shots)) for params in params_list]

    @abstractmethod
    def _execute(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """Execute at one point: counts {bitstring: occurrences} (see execute_compiled)."""
        pass

    @abstractmethod
    def expectation_value_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        hamiltonian: list[tuple[float, str]],
    ) -> float:
        """
        Compute ⟨ψ|H|ψ⟩ for a pre-compiled circuit.

        Args:
            compiled:    CompiledCircuit produced by compile().
            params:      symbolic name → float. Pass {} for concrete circuits.
            hamiltonian: list of (coefficient, pauli_str) tuples.
                         pauli_str contains only 'I', 'X', 'Y', 'Z'.
                         Example: [(0.5, 'ZZI'), (-1.0, 'IXI')]

        Returns:
            Expectation value as a float.
        """
        pass

    @final
    def execute(self, circuit: QCircuit, shots: int) -> Counts:
        """Execute a concrete circuit. Compiles then runs with empty params."""
        return self.execute_compiled(self.compile(circuit), {}, shots)

    @final
    def expectation_value(
        self, circuit: QCircuit, hamiltonian: list[tuple[float, str]]
    ) -> float:
        """Compute ⟨ψ|H|ψ⟩ for a concrete circuit."""
        return self.expectation_value_compiled(self.compile(circuit), {}, hamiltonian)

    def _prepare(self, circuit: QCircuit) -> QCircuit:
        """
        Flatten and validate a circuit before backend translation.
        Called at the top of every compile() implementation.

        Returns a flat QCircuit (no BoxInstructions).
        Symbolic parameters are preserved — compile() decides whether to
        keep them symbolic (Qiskit) or require them bound (Numpy).
        """
        return circuit.flatten()

    def _check_concrete(self, circuit: QCircuit) -> None:
        """
        Raise if the circuit has unbound symbolic parameters.
        Call this inside compile() for runners that cannot handle symbolic params.

        Raises:
            ValueError: listing the unbound parameter names.
        """
        params = circuit.parameters()
        if params:
            raise ValueError(
                f"Circuit has unbound symbolic parameters: {params}. "
                "Bind all parameters before executing, or use compile() "
                "with a variational runner."
            )

    def _check_qubit_limit(self, circuit: QCircuit, max_qubits: int) -> None:
        """
        Raise if the circuit exceeds the runner's qubit capacity.
        Call this inside compile() for runners with a hard qubit limit.

        Raises:
            ValueError: with the runner name, actual count, and limit.
        """
        if circuit.num_qubits > max_qubits:
            raise ValueError(
                f"{type(self).__name__} supports at most {max_qubits} qubits "
                f"(circuit has {circuit.num_qubits})."
            )

    # Parameter resolution helpers

    @staticmethod
    def _mcx_parts(inst) -> tuple[list[int], int, list[int]]:
        """
        Split an mcx instruction into (controls, target, ancillas).

        QCircuit.mcx stores qubits as controls + (target,) + ancillas, with the
        number of controls in params[0]. The ancillas are a hint (clean qubits
        the runner may borrow): simulators apply the gate natively and ignore
        them, runners that must decompose it may use them.
        """
        n = int(float(inst.params[0])) if inst.params else len(inst.qubits) - 1
        return list(inst.qubits[:n]), inst.qubits[n], list(inst.qubits[n + 1 :])

    @classmethod
    def _mcx_wires(cls, inst) -> tuple[list[int], int]:
        """(controls, target) of an mcx instruction, ancillas dropped."""
        controls, target, _ = cls._mcx_parts(inst)
        return controls, target

    def _resolve_numeric_param(self, p: Any, bound_params: dict[str, float]) -> float:
        """
        Resolve a parameter to a plain float.
        Used by runners without native symbolic variables (Numpy, PennyLane).
        """
        if hasattr(p, "bind"):
            return float(p.bind(bound_params))
        return float(p)

    def _resolve_symbolic_param(
        self, p: Any, param_map: dict, create_var_fn: callable
    ) -> Any:
        """
        Translate a Parameter AST node into a backend symbolic expression
        (e.g. Qiskit's ParameterExpression).
        Used by runners with native symbolic support.
        """
        if isinstance(p, (int, float)):
            return float(p)

        if type(p).__name__ != "Parameter":
            raise TypeError(
                f"Expected numeric value or Parameter instance, got {type(p)}"
            )

        def traverse(node):
            """Recursively rebuild a Parameter AST with the backend's own variable type."""
            node_type = type(node).__name__
            if node_type == "_Const":
                return node.value
            if node_type == "_Symbol":
                if node.name not in param_map:
                    param_map[node.name] = create_var_fn(node.name)
                return param_map[node.name]
            left = traverse(node.left._node)
            if node.op == "neg":
                return -left
            right = traverse(node.right._node)
            if node.op == "add":
                return left + right
            if node.op == "sub":
                return left - right
            if node.op == "mul":
                return left * right
            if node.op == "div":
                return left / right

        return traverse(p._node)


def counts_by_clbit(counts: "Counts", sources: np.ndarray) -> "Counts":
    """
    Counts of outcomes over every qubit, keyed by classical bit instead
    (clbit 0 leftmost; a clbit nothing is measured into reads 0). Outcomes
    that differ only on unmeasured qubits are merged, in numeric order.

    Args:
        counts:  outcomes over every qubit, qubit 0 leftmost.
        sources: clbit_sources() of the circuit.
    """
    full = counts.bits
    bits = np.zeros((len(full), len(sources)), dtype=np.uint8)
    measured = sources >= 0
    bits[:, measured] = full[:, sources[measured]]
    rows, inverse = np.unique(bits, axis=0, return_inverse=True)
    occ = np.bincount(inverse.ravel(), weights=counts.occ, minlength=len(rows)).astype(np.int64)
    return Counts(bits=rows, occ=occ)
