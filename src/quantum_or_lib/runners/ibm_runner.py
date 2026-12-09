"""
quantum_or_lib/runners/ibm_runner.py

Runner for real IBM Quantum hardware via qiskit_ibm_runtime.

Features:
    - Full support for V2 Primitives (SamplerV2, EstimatorV2).
    - Automatic ISA routing via PassManager.
    - FakeBackend injection for local testing without API calls.
    - Clean OS-standard credential management (XDG Base Directory / AppData).
"""

import os
import json
import sys
import getpass
from pathlib import Path

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.runners._hamiltonian import to_sparse_pauli_op
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.utils.optional import require

try:
    from platformdirs import user_config_dir

    CONFIG_DIR = Path(user_config_dir("quantum_or_lib"))
except ImportError:
    if os.name == "nt":
        CONFIG_DIR = Path(os.getenv("APPDATA", "~")) / "quantum_or_lib"
    else:
        CONFIG_DIR = Path(os.getenv("XDG_CONFIG_HOME", "~/.config")) / "quantum_or_lib"
    CONFIG_DIR = CONFIG_DIR.expanduser()


class IBMRunner(BaseRunner):
    """
    IBM Quantum hardware runner using qiskit_ibm_runtime V2 primitives.

    Translates the QCircuit IR into Qiskit QuantumCircuits, routes them
    through a PassManager for ISA compliance, and submits jobs to real
    IBM Quantum hardware or a FakeBackend for local testing.

    Symbolic parameters are preserved across compilation so variational
    circuits (VQE, QAOA) can be re-executed with different parameter values
    without recompilation.

    Args:
        token:             IBM Quantum API token. If omitted, the runner looks
                           for credentials in this order:
                           (1) ``QISKIT_IBM_TOKEN`` environment variable,
                           (2) ``~/.config/quantum_or_lib/ibm_config.json``,
                           (3) legacy ``~/.qiskit/qiskit-ibm.json``,
                           (4) interactive prompt (TTY only).
        instance:          IBM Quantum instance string, e.g. ``"ibm-q/open/main"``.
                           Defaults to the instance stored in the config file, if any.
        backend_name:      Name of the target backend, e.g. ``"ibm_brisbane"``.
                           If omitted, the least busy operational backend is selected.
                           Pass a FakeBackend object directly to skip authentication.
        service:           Pre-authenticated ``QiskitRuntimeService`` instance.
                           If provided, ``token`` and ``instance`` are ignored.
        resilience_level:  Error mitigation level for EstimatorV2 (0–2). Defaults to 1.

    Raises:
        ImportError: if ``qiskit-ibm-runtime`` is not installed.
        ValueError:  if no token can be found and the shell is not interactive.

    Example:
        runner = IBMRunner(backend_name="ibm_brisbane")
        compiled = runner.compile(circuit)
        counts = runner.execute_compiled(compiled, {"theta": 0.5}, shots=1024)
    """

    def __init__(
        self,
        token: str = None,
        instance: str = None,
        backend_name=None,
        service=None,
        resilience_level: int = 1,
    ):
        """Connect to IBM Quantum and select a backend; see the class docstring for the arguments."""
        require("qiskit_ibm_runtime", "ibm", feature="IBMRunner")

        print("Backend: IBMRunner")
        print("==================================")
        self.resilience_level = resilience_level

        if backend_name is not None and not isinstance(backend_name, str):
            # FakeBackend passed directly — skip authentication entirely.
            self._service = None
            self._backend = backend_name
        else:
            final_token, final_instance = self._resolve_credentials(token, instance)
            self._service = self._init_service(final_token, final_instance, service)
            self._backend = self._init_backend(backend_name)

    def _resolve_credentials(self, token: str, instance: str) -> tuple[str, str]:
        """
        Resolve IBM Quantum credentials from all available sources.

        Resolution order:
            1. ``token`` argument passed directly.
            2. ``QISKIT_IBM_TOKEN`` environment variable.
            3. ``~/.config/quantum_or_lib/ibm_config.json``.
            4. Legacy ``~/.qiskit/qiskit-ibm.json``.
            5. Interactive TTY prompt (saves result to config file).

        Args:
            token:    Explicit token, or None to trigger resolution.
            instance: Explicit instance, or None to fall back to stored value.

        Returns:
            Tuple of ``(token, instance)`` strings ready for authentication.

        Raises:
            ValueError: if no token can be found and the shell is not interactive.
        """
        if token:
            return token, instance

        if os.environ.get("QISKIT_IBM_TOKEN"):
            return None, instance

        clean_token, clean_instance = self._load_clean_config()
        if clean_token:
            return clean_token, clean_instance or instance

        legacy_file = Path.home() / ".qiskit" / "qiskit-ibm.json"
        if legacy_file.exists():
            return None, instance

        if sys.stdout.isatty():
            print("\n[IBMRunner] No IBM Quantum token found.")
            new_token = getpass.getpass(
                "Paste your token (masked characters): "
            ).strip()
            if new_token:
                self._save_clean_config(new_token, instance or "ibm-q/open/main")
                return new_token, instance or "ibm-q/open/main"
            raise ValueError("Empty token. Aborting.")

        raise ValueError(
            "No IBM Quantum token found and shell is not interactive. "
            "Set the QISKIT_IBM_TOKEN environment variable."
        )

    def _load_clean_config(self) -> tuple[str | None, str | None]:
        """
        Load token and instance from the local config file.

        Returns:
            Tuple of ``(token, instance)``, or ``(None, None)`` if not found.
        """
        config_file = CONFIG_DIR / "ibm_config.json"
        if config_file.exists():
            try:
                with open(config_file, "r") as f:
                    data = json.load(f)
                return data.get("token"), data.get("instance")
            except Exception:
                pass
        return None, None

    def _save_clean_config(self, token: str, instance: str) -> None:
        """
        Persist token and instance to the local config file.

        Args:
            token:    IBM Quantum API token.
            instance: IBM Quantum instance string.
        """
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config_file = CONFIG_DIR / "ibm_config.json"
        with open(config_file, "w") as f:
            json.dump({"token": token, "instance": instance}, f, indent=4)
        print(f"Token saved to: {config_file}\n")

    def _init_service(self, token: str, instance: str, service) -> object:
        """
        Instantiate or reuse a ``QiskitRuntimeService``.

        Args:
            token:    API token, or None to rely on environment / saved credentials.
            instance: IBM Quantum instance string.
            service:  Pre-authenticated service instance; returned as-is if provided.

        Returns:
            Authenticated ``QiskitRuntimeService``.
        """
        from qiskit_ibm_runtime import QiskitRuntimeService

        if service is not None:
            return service
        kwargs = {"channel": "ibm_quantum"}
        if token:
            kwargs["token"] = token
        if instance:
            kwargs["instance"] = instance
        return QiskitRuntimeService(**kwargs)

    def _init_backend(self, backend_name: str | None) -> object:
        """
        Select a backend by name, or pick the least busy operational device.

        Args:
            backend_name: Target backend name, or None to auto-select.

        Returns:
            IBM Quantum backend object.
        """
        if backend_name:
            return self._service.backend(backend_name)
        return self._service.least_busy(simulator=False, operational=True)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten, translate, and route a circuit into IBM ISA-compliant form.

        Symbolic parameters are preserved as Qiskit ``Parameter`` objects so
        the routed circuit can be re-executed with different values without
        recompilation.

        Args:
            circuit: QCircuit to compile. May contain BoxInstructions and
                     symbolic parameters.

        Returns:
            CompiledCircuit where:
                - ``native``    is the ISA-compliant transpiled ``QuantumCircuit``.
                - ``param_map`` maps symbolic parameter names to their
                  corresponding Qiskit ``Parameter`` objects.
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        flat = self._prepare(circuit)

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
                # A plain MCX gate: Qiskit's transpiler synthesises it for the
                # hardware and already borrows idle qubits as auxiliaries, so
                # the ancilla hint is not needed.
                controls, target = self._mcx_wires(inst)
                native_qc.mcx(controls, target)
            elif gate == "cswap":
                native_qc.cswap(*q_args)
            elif gate == "barrier":
                native_qc.barrier(*q_args)
            elif gate == "measure":
                native_qc.measure(q_args[0], inst.clbits[0])

        pm = generate_preset_pass_manager(optimization_level=1, backend=self._backend)
        transpiled = pm.run(native_qc)
        return CompiledCircuit(native=transpiled, param_map=param_map)

    def _execute(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        shots: int,
    ) -> dict[str, int]:
        """
        Execute a pre-compiled circuit on IBM hardware with concrete parameter values.

        Binds ``params`` into the ISA circuit and submits a SamplerV2 job.
        Bit order is reversed to match the QCircuit convention (qubit 0 = leftmost bit).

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

        from qiskit_ibm_runtime import SamplerV2 as Sampler

        bindings = {compiled.param_map[name]: value for name, value in params.items()}
        bound_qc = compiled.native.assign_parameters(bindings)

        result = Sampler(mode=self._backend).run([bound_qc], shots=shots).result()
        reg_name = list(result[0].data.keys())[0]
        raw_counts = result[0].data[reg_name].get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()}

    def expectation_value_compiled(
        self,
        compiled: CompiledCircuit,
        params: dict[str, float],
        hamiltonian: list[tuple[float, str]],
    ) -> float:
        """
        Compute ⟨ψ|H|ψ⟩ on IBM hardware using EstimatorV2.

        The operator layout is adjusted to match the ISA-routed circuit before
        submission. Error mitigation is applied at the ``resilience_level``
        set at construction.

        Args:
            compiled:    CompiledCircuit produced by :meth:`compile`.
            params:      Symbolic name → float. Pass ``{}`` for concrete circuits.
            hamiltonian: List of ``(coefficient, pauli_str)`` tuples.
                         ``pauli_str`` contains only ``'I'``, ``'X'``, ``'Y'``, ``'Z'``.
                         Example: ``[(0.5, 'ZZI'), (-1.0, 'IXI')]``

        Returns:
            Expectation value as a float.
        """
        from qiskit_ibm_runtime import EstimatorV2 as Estimator

        bindings = {compiled.param_map[name]: value for name, value in params.items()}
        bound_qc = compiled.native.assign_parameters(bindings)

        operator = to_sparse_pauli_op(hamiltonian)
        operator = operator.apply_layout(compiled.native.layout)

        estimator = Estimator(mode=self._backend)
        estimator.options.resilience_level = self.resilience_level

        result = estimator.run([(bound_qc, operator)]).result()
        return float(result[0].data.evs)

    @property
    def backend_name(self) -> str:
        """Name of the active IBM Quantum backend."""
        return self._backend.name
