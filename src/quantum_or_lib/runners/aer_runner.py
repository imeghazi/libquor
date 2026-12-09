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
from quantum_or_lib.utils.optional import require


# max_memory_mb given to Aer's MPS simulator when the user sets none: large
# enough to disable its (very pessimistic) pre-run memory check.
_MPS_UNCHECKED_MEMORY_MB = 10**12


class AerRunner(BaseRunner):
    """
    Local Qiskit Aer simulator runner.

    Translates the QCircuit IR into Qiskit QuantumCircuits, transpiles them
    once at compile time, and re-executes with bound parameters for variational
    algorithms without recompilation overhead.

    Supports both shot-based and statevector-exact expectation values.

    Args:
        method:               Aer simulation method. Defaults to ``"automatic"``.
                              Other options: ``"statevector"``, ``"density_matrix"``, etc.
        use_shots_for_expval: If True, expectation values are estimated from
                              shot counts (8192 shots) rather than computed exactly
                              via ``StatevectorEstimator``. Defaults to False.
        seed:                 Optional RNG seed for reproducible simulation.

    Raises:
        ImportError: if ``qiskit-aer`` is not installed.

    Example:
        runner = AerRunner(method="statevector", seed=42)
        compiled = runner.compile(circuit)
        counts = runner.execute_compiled(compiled, {"theta": 0.5}, shots=1024)
    """

    def __init__(
        self,
        use_shots_for_expval: bool = False,
        seed: int | None = None,
        **kwargs,
    ):
        """
        Args:
            use_shots_for_expval: estimate expectation values from shots instead
                                  of the exact statevector.
            seed:                 simulator seed for reproducible sampling.
            **kwargs:             forwarded to qiskit_aer.AerSimulator (e.g. method,
                                  max_parallel_threads, max_memory_mb).

        Raises:
            ImportError: if qiskit-aer is not installed.
        """
        require("qiskit_aer", "qiskit", feature="AerRunner")

        self.args = kwargs
        self.use_shots_for_expval = use_shots_for_expval
        self.seed = seed
        self.backend = self._init_backend()

        if "method" in kwargs and kwargs["method"] == "matrix_product_state":
            self.backend.set_max_qubits(63)

    def _init_backend(self):
        """
        Instantiate and return the AerSimulator backend.

        Returns:
            AerSimulator: configured Aer backend instance.
        """
        from qiskit_aer import AerSimulator

        max_threads = self.args.get("max_parallel_threads", 0)
        max_mem = self.args.get("max_memory_mb", 0)
        print("Backend: AerRunner")
        print("==================================")
        print("AerRunner initialization")
        print(
            f"- Maximum number of threads: {None if max_threads == 0 else max_threads}"
        )
        print(f"- Maximum size of memory: {None if max_mem == 0 else max_mem}")
        print("==================================")

        kwargs = self.args
        if self.seed is not None:
            kwargs["seed_simulator"] = self.seed
        return AerSimulator(**kwargs)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten, translate, and transpile a circuit into Aer-native form.

        Symbolic parameters are preserved as Qiskit ``Parameter`` objects
        so the transpiled circuit can be re-executed with different values
        without recompilation.

        Args:
            circuit: QCircuit to compile. May contain BoxInstructions and
                     symbolic parameters.

        Returns:
            CompiledCircuit where:
                - ``native``    is the transpiled Qiskit ``QuantumCircuit``.
                - ``param_map`` maps symbolic parameter names to their
                  corresponding Qiskit ``Parameter`` objects.

        Raises:
            ValueError: if the circuit contains an unrecognised gate.
        """
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import Parameter

        flat = self._prepare(circuit)

        if self.backend.name == "aer_simulator_matrix_product_state":
            self.backend.set_max_qubits(flat.num_qubits)
            # Aer's pre-run MPS memory estimate assumes every 2-qubit gate may
            # double a bond dimension, so deep circuits are refused (e.g. 10^11
            # MB for a Grover oracle actually using a few hundred MB). Skip the
            # check unless the user set a limit.
            if not self.args.get("max_memory_mb"):
                self.backend.set_options(max_memory_mb=_MPS_UNCHECKED_MEMORY_MB)

        native_qc = QuantumCircuit(flat.num_qubits, flat.num_clbits)
        param_map = {}

        for inst in flat.instructions:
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
            elif gate == "mcx":
                # Simulator: applied natively, the ancilla hint is not needed.
                controls, target = self._mcx_wires(inst)
                native_qc.mcx(controls, target)
            elif gate == "cswap":
                native_qc.cswap(*q_args)
            elif gate == "barrier":
                native_qc.barrier(*q_args)
            elif gate == "measure":
                native_qc.measure(q_args[0], inst.clbits[0])

        transpiled = transpile(native_qc, self.backend)
        return CompiledCircuit(native=transpiled, param_map=param_map)

    def _execute(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        shots: int,
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit with concrete parameter values.

        Binds ``params`` into the transpiled Qiskit circuit and runs it
        on the Aer backend. Bit order is reversed to match the QCircuit
        convention (qubit 0 = leftmost bit).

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

        bindings = {compiled.param_map[name]: value for name, value in params.items()}
        bound_qc = compiled.native.assign_parameters(bindings)
        raw_counts = self.backend.run(bound_qc, shots=shots).result().get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()}

    def expectation_value_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        hamiltonian: list[tuple[float, str]],
    ) -> float:
        """
        Compute ⟨ψ|H|ψ⟩ for a pre-compiled circuit.

        By default uses Qiskit's ``StatevectorEstimator`` for an exact result.
        If ``use_shots_for_expval=True`` was set at construction, falls back
        to shot-based estimation via :meth:`execute_compiled` (8192 shots).

        Args:
            compiled:    CompiledCircuit produced by :meth:`compile`.
            params:      Symbolic name → float. Pass ``{}`` for concrete circuits.
            hamiltonian: List of ``(coefficient, pauli_str)`` tuples.
                         ``pauli_str`` contains only ``'I'``, ``'X'``, ``'Y'``, ``'Z'``.
                         Example: ``[(0.5, 'ZZI'), (-1.0, 'IXI')]``

        Returns:
            Expectation value as a float.
        """
        if self.use_shots_for_expval:
            native = compiled.native
            if native.num_clbits == 0:
                # Expectation circuits (e.g. QAOA's) carry no measurements:
                # measure every qubit, else Aer returns no counts.
                native = native.measure_all(inplace=False)
            return expectation_from_counts(
                self.execute_compiled(
                    CompiledCircuit(native=native, param_map=compiled.param_map),
                    params,
                    shots=8192,
                ),
                hamiltonian,
            )

        from qiskit.primitives import StatevectorEstimator

        bindings = {compiled.param_map[name]: value for name, value in params.items()}
        bound_qc = compiled.native.assign_parameters(bindings)
        operator = to_sparse_pauli_op(hamiltonian)

        result = StatevectorEstimator().run([(bound_qc, operator)]).result()
        return float(result[0].data.evs)
