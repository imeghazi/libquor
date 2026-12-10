"""
quantum_or_lib/runners/myqlm_runner.py

Runner for Atos/Eviden myQLM framework.

Uses myQLM's local QPUs (PyLinalg by default) to execute circuits and
compute expectation values. Fully supports parametric compilation for VQE/QAOA.
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit, clbit_sources
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.utils.optional import require


class MyQlmRunner(BaseRunner):
    """
    myQLM simulator runner.

    Translates the QCircuit IR into myQLM Programs, compiles them into native
    myQLM circuits, and submits jobs to a local QPU. Symbolic parameters are
    preserved as myQLM variables for variational re-execution without recompilation.

    Args:
        qpu_name: Name of the myQLM QPU to use. Defaults to ``"PyLinalg"``,
                  the exact statevector simulator. Any QPU name accepted by
                  ``qat.qpus`` can be passed.

    Raises:
        ImportError: if ``myqlm`` is not installed.

    Example:
        runner = MyQlmRunner()
        compiled = runner.compile(circuit)
        counts = runner.execute_compiled(compiled, {"theta": 0.5}, shots=1024)
    """

    def __init__(self, qpu_name: str = "PyLinalg"):
        """Initialise the QPU; see the class docstring for the arguments."""
        require("qat.lang.AQASM", "myqlm", feature="MyQlmRunner")

        print("Backend: MyQlmRunner")
        print("==================================")

        self.qpu_name = qpu_name
        self.qpu = self._init_qpu(qpu_name)

    def _init_qpu(self, qpu_name: str) -> object:
        """
        Instantiate the myQLM QPU by name.

        Args:
            qpu_name: QPU identifier. ``"PyLinalg"`` maps to
                      ``qat.qpus.PyLinalg``; all other values fall back to
                      ``get_default_qpu()``.

        Returns:
            Instantiated myQLM QPU object.
        """
        if qpu_name == "PyLinalg":
            from qat.qpus import PyLinalg

            return PyLinalg()
        from qat.qpus import get_default_qpu

        return get_default_qpu()

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten and translate a circuit into a native myQLM circuit.

        Symbolic parameters are preserved as myQLM ``Variable`` objects so
        the circuit can be re-executed with different values without recompilation.

        Args:
            circuit: QCircuit to compile. May contain BoxInstructions and
                     symbolic parameters.

        Returns:
            CompiledCircuit where:
                - ``native``    is the myQLM ``Circuit`` object.
                - ``param_map`` maps symbolic parameter names to their
                  corresponding myQLM ``Variable`` objects.
        """
        import qat.lang.AQASM as qlm

        flat = self._prepare(circuit)

        prog = qlm.Program()
        qreg = prog.qalloc(flat.num_qubits)
        creg = prog.calloc(flat.num_clbits) if flat.num_clbits > 0 else None
        param_map = {}

        for inst in flat.instructions:
            p_vals = [
                self._resolve_symbolic_param(
                    p, param_map, lambda name: prog.new_var(float, name)
                )
                for p in inst.params
            ]
            q_args = [qreg[i] for i in inst.qubits]
            gate = inst.gate

            if gate == "h":
                prog.apply(qlm.H, *q_args)
            elif gate == "x":
                prog.apply(qlm.X, *q_args)
            elif gate == "y":
                prog.apply(qlm.Y, *q_args)
            elif gate == "z":
                prog.apply(qlm.Z, *q_args)
            elif gate == "rx":
                prog.apply(qlm.RX(p_vals[0]), *q_args)
            elif gate == "ry":
                prog.apply(qlm.RY(p_vals[0]), *q_args)
            elif gate == "rz":
                prog.apply(qlm.RZ(p_vals[0]), *q_args)
            elif gate == "p":
                prog.apply(qlm.PH(p_vals[0]), *q_args)
            elif gate == "cx":
                prog.apply(qlm.CNOT, *q_args)
            elif gate == "cp":
                prog.apply(qlm.PH(p_vals[0]).ctrl(), *q_args)
            elif gate == "swap":
                prog.apply(qlm.SWAP, *q_args)
            elif gate == "ccx":
                prog.apply(qlm.CCNOT, *q_args)
            elif gate == "cswap":
                prog.apply(qlm.SWAP.ctrl(), *q_args)
            elif gate == "measure":
                c_args = [creg[i] for i in inst.clbits]
                prog.measure(q_args, c_args)
            elif gate == "mcx":
                controls, target = self._mcx_wires(inst)
                prog.apply(
                    qlm.X.ctrl(len(controls)),
                    *[qreg[i] for i in controls],
                    qreg[target],
                )
            elif gate == "barrier":
                pass
            else:
                raise ValueError(f"MyQlmRunner: unsupported gate '{gate}'.")

        # Samples are over every qubit: execute_compiled keys them by clbit.
        return CompiledCircuit(
            native=prog.to_circ(), param_map=param_map, clbit_sources=clbit_sources(flat)
        )

    def _execute(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        shots: int,
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit with concrete parameter values.

        Binds ``params`` into the myQLM circuit, submits a sampling job to
        the QPU, and parses the result into standard bitstring counts.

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

        bound_circ = compiled.native.bind_variables(params)
        result = self.qpu.submit(bound_circ.to_job(nbshots=shots))
        return self._parse_counts(result, compiled.native.nbqbits, shots)

    def expectation_value_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        hamiltonian: list[tuple[float, str]],
    ) -> float:
        """
        Compute ⟨ψ|H|ψ⟩ using myQLM's native Observable mechanism.

        Constructs a myQLM ``Observable`` from the Hamiltonian, binds parameters,
        and submits an OBS job to the QPU for exact evaluation.

        Args:
            compiled:    CompiledCircuit produced by :meth:`compile`.
            params:      Symbolic name → float. Pass ``{}`` for concrete circuits.
            hamiltonian: List of ``(coefficient, pauli_str)`` tuples.
                         ``pauli_str`` contains only ``'I'``, ``'X'``, ``'Y'``, ``'Z'``.
                         Example: ``[(0.5, 'ZZI'), (-1.0, 'IXI')]``

        Returns:
            Expectation value as a float.
        """
        from qat.core import Observable, Term

        bound_circ = compiled.native.bind_variables(params)

        obs = Observable(bound_circ.nbqbits)
        for coef, pauli_str in hamiltonian:
            op_str, q_indices = "", []
            for i, char in enumerate(pauli_str):
                if char != "I":
                    op_str += char
                    q_indices.append(i)
            obs.add_term(Term(coef, op_str, q_indices))

        result = self.qpu.submit(bound_circ.to_job(job_type="OBS", observable=obs))
        return float(result.value)

    def _parse_counts(self, result, num_qubits: int, shots: int) -> dict[str, int]:
        """
        Convert myQLM result samples into standard bitstring counts.

        myQLM aggregates shots into one sample per state with an empirical
        ``probability``; counts are recovered as round(probability * shots).
        myQLM already prints qubit 0 as the leftmost bit, which matches the
        QCircuit convention, so no reversal is applied.

        Args:
            result:     myQLM job result object.
            num_qubits: total number of qubits, used for zero-padding.
            shots:      number of shots the job was submitted with.

        Returns:
            Dict mapping bitstring → count.
        """
        counts = {}
        for sample in result:
            state_str = str(sample.state).replace("|", "").replace(">", "")
            state_str = state_str.zfill(num_qubits)
            n = int(round(sample.probability * shots))
            if n > 0:
                counts[state_str] = counts.get(state_str, 0) + n
        return counts
