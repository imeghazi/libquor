"""
quantum_or_lib/runners/_base.py

Abstract base class for all runners.
Not part of the public API.

Every runner must implement:
    _to_backend(circuit)                      -> backend-native circuit
    execute(circuit, shots)                   -> dict[str, int]
    expectation_value(circuit, hamiltonian)   -> float

Optionally:
    compile(circuit)                          -> CompiledCircuit
    execute_compiled(compiled, params)        -> dict[str, int]
    filtered_expectation_value(...)           -> float  (FVQE only)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from quantum_or_lib.core.circuit import QCircuit


@dataclass
class CompiledCircuit:
    """
    A pre-transpiled backend circuit with parameter slots.
    Produced by runner.compile(), consumed by runner.execute_compiled().

    Attributes:
        native:     backend-specific transpiled circuit object.
        param_map:  symbolic name → backend parameter object.
                    Empty if the circuit had no symbolic parameters.
    """
    native:    Any
    param_map: dict[str, Any] = field(default_factory=dict)


class BaseRunner(ABC):
    """
    Minimal contract every runner must satisfy.

    A runner is responsible for:
        - Translating a QCircuit (pure IR) into its backend's native format.
        - Executing the circuit and returning measurement counts.
        - Computing expectation values of Hamiltonians.

    Algorithms never import backend libraries directly —
    all backend-specific code lives exclusively in runners.
    """

    @abstractmethod
    def _to_backend(self, circuit: QCircuit):
        """
        Translate a flat, concrete QCircuit into the backend's native format.
        Called internally by execute() and expectation_value().

        Args:
            circuit: flat (no BoxInstructions) and concrete (no symbolic params) QCircuit.

        Returns:
            Backend-native circuit object.
        """
        pass

    @abstractmethod
    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        """
        Execute the circuit and return measurement counts.

        Args:
            circuit: QCircuit to execute. Must have classical bits and measurements.
            shots:   number of times to sample the circuit.

        Returns:
            Dict mapping bitstring (str) to occurrence count (int).
            Example: {'00': 512, '11': 512}

        Raises:
            ValueError: if shots <= 0.
            ValueError: if circuit has unbound symbolic parameters.
        """
        pass

    @abstractmethod
    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """
        Compute the expectation value ⟨ψ|H|ψ⟩.

        Args:
            circuit:     QCircuit preparing |ψ⟩. No measurements needed.
            hamiltonian: list of (coefficient, pauli_str) tuples.
                         pauli_str contains only 'I', 'X', 'Y', 'Z'.
                         Example: [(0.5, 'ZZI'), (-1.0, 'IXI')]

        Returns:
            Expectation value as a float.
        """
        pass

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Pre-transpile a (possibly symbolic) circuit once.
        The result can be re-executed with different parameter values
        without recompilation — intended for variational algorithms (FVQE, VQE).

        Args:
            circuit: QCircuit, may contain symbolic parameters.

        Returns:
            CompiledCircuit holding the backend-native transpiled circuit
            and a mapping from symbolic names to backend parameter objects.

        Raises:
            NotImplementedError: if the runner does not support pre-compilation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement compile(). "
            "Override this method to support pre-transpiled parametric circuits."
        )

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit with concrete parameter values.
        Much faster than execute() for repeated calls with different parameters.

        Args:
            compiled: CompiledCircuit produced by compile().
            params:   symbolic name → float value for all unbound parameters.
            shots:    number of shots.

        Returns:
            Dict mapping bitstring to count.

        Raises:
            NotImplementedError: if the runner does not support pre-compilation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement execute_compiled(). "
            "Override this method to support pre-transpiled parametric circuits."
        )
        
    def expectation_value_compiled():
        pass

    # ------------------------------------------------------------------
    # Shared helpers

    def _check_concrete(self, circuit: QCircuit):
        """Raise if circuit has unbound symbolic parameters."""
        params = circuit.parameters()
        if params:
            raise ValueError(
                f"Circuit has unbound symbolic parameters: {params}. "
                "Call circuit.bind(...) before executing."
            )

    def _prepare(self, circuit: QCircuit):
        """Flatten and validate a circuit before backend translation."""
        self._check_concrete(circuit)
        return circuit.flatten()
    
    
    def _decompose_mcx(self, controls, target, ancillas):
            """
            Returns a list of Instructions (ccx, cx) decomposing an mcx gate.
            Uses a standard ladder decomposition.
            """
            n = len(controls)
            if n == 0:
                return [Instruction("x", (target,))]
            if n == 1:
                return [Instruction("cx", (controls[0], target))]
            if n == 2:
                return [Instruction("ccx", (controls[0], controls[1], target))]
            
            if not ancillas or len(ancillas) < n - 2:
                raise ValueError(f"MCX with {n} controls requires at least {n-2} ancillas.")
            
            ops = []
            # Ladder up
            ops.append(Instruction("ccx", (controls[0], controls[1], ancillas[0])))
            for i in range(2, n):
                ops.append(Instruction("ccx", (controls[i], ancillas[i - 2], ancillas[i - 1])))
            
            # Target flip
            ops.append(Instruction("cx", (ancillas[n - 2], target)))
            
            # Ladder down (uncompute)
            for i in range(n - 1, 1, -1):
                ops.append(Instruction("ccx", (controls[i], ancillas[i - 2], ancillas[i - 1])))
            ops.append(Instruction("ccx", (controls[0], controls[1], ancillas[0])))
            
            return ops
        
    def _resolve_symbolic_param(self, p: Any, param_map: dict, create_var_fn: callable) -> Any:
        """
        Resolves a parameter into a backend-specific symbolic variable.
        Handles both strings ("gamma_0") and tuples (("gamma_0", 2.0)).
        
        Args:
            p: The parameter to resolve.
            param_map: Dictionary tracking already created variables.
            create_var_fn: A lambda/function that takes a string name and returns 
                           a backend-specific symbolic variable.
        """
        if isinstance(p, str):
            if p not in param_map:
                param_map[p] = create_var_fn(p)
            return param_map[p]
            
        if isinstance(p, tuple) and len(p) == 2:
            name, coeff = p
            if name not in param_map:
                param_map[name] = create_var_fn(name)
            return param_map[name] * coeff
            
        return p

    def _resolve_numeric_param(self, p: Any, bound_params: dict[str, float]) -> float:
        """
        Resolves a parameter into a pure float based on bound values.
        Used by backends without native symbolic variables (Numpy, PennyLane).
        """
        if isinstance(p, str):
            return bound_params[p]
            
        if isinstance(p, tuple) and len(p) == 2:
            name, coeff = p
            return bound_params[name] * coeff
            
        return float(p)