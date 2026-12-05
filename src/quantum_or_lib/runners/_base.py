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

Subclasses must implement:
    compile(circuit)                              -> CompiledCircuit
    execute_compiled(compiled, params, shots)     -> dict[str, int]
    expectation_value_compiled(compiled, params, hamiltonian) -> float
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, final

from quantum_or_lib.core.circuit import QCircuit


@dataclass
class CompiledCircuit:
    """
    A pre-compiled circuit ready for repeated execution with different parameters.

    Attributes:
        native:    backend-specific circuit object (flat and concrete).
        param_map: symbolic name → backend parameter object.
                   Empty dict if the circuit has no symbolic parameters.
    """

    native: Any
    param_map: dict[str, Any] = field(default_factory=dict)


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

    @abstractmethod
    def execute_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        shots: int,
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit with concrete parameter values.

        Args:
            compiled: CompiledCircuit produced by compile().
            params:   symbolic name → float for all unbound parameters.
                      Pass {} for concrete circuits.
            shots:    number of times to sample.

        Returns:
            Dict mapping bitstring → count. Example: {'00': 512, '11': 512}

        Raises:
            ValueError: if shots <= 0.
            ValueError: if a required parameter is missing from params.
        """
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
    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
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
    def _mcx_wires(inst) -> tuple[list[int], int]:
        """
        Split an mcx instruction into (controls, target).

        QCircuit.mcx stores qubits as controls + (target,) + ancillas, with the
        number of controls in params[0]; ancillas are dropped here because
        every backend applies the multi-controlled X natively.
        """
        n = int(inst.params[0]) if inst.params else len(inst.qubits) - 1
        return list(inst.qubits[:n]), inst.qubits[n]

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
