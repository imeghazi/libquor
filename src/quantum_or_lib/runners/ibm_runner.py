"""
quantum_or_lib/runners/ibm_runner.py

Runner for real IBM Quantum hardware via qiskit_ibm_runtime.

Features:
- Full support for V2 Primitives (SamplerV2, EstimatorV2).
- Automatic ISA routing and PassManager integration.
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

try:
    from platformdirs import user_config_dir
    CONFIG_DIR = Path(user_config_dir("quantum_or_lib"))
except ImportError:
    if os.name == 'nt':
        CONFIG_DIR = Path(os.getenv('APPDATA', '~')) / "quantum_or_lib"
    else:
        CONFIG_DIR = Path(os.getenv('XDG_CONFIG_HOME', '~/.config')) / "quantum_or_lib"
    CONFIG_DIR = CONFIG_DIR.expanduser()


class IBMRunner(BaseRunner):
    """
    IBM Quantum hardware runner using qiskit_ibm_runtime primitives.
    """

    def __init__(
        self,
        token: str = None,
        instance: str = None,
        backend_name=None,
        service=None,
        resilience_level: int = 1,
    ):
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
        except ImportError:
            raise ImportError(
                "qiskit-ibm-runtime is required for IBMRunner. "
                "Install it with: pip install .[ibm]"
            )

        self.resilience_level = resilience_level

        if backend_name is not None and not isinstance(backend_name, str):
            self._service = None
            self._backend = backend_name
        else:
            final_token, final_instance = self._resolve_credentials(token, instance)
            self._service = self._init_service(final_token, final_instance, service)
            self._backend = self._init_backend(backend_name)

    # ------------------------------------------------------------------
    # Token Management & Auth
    # ------------------------------------------------------------------

    def _resolve_credentials(self, token, instance):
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
            new_token = getpass.getpass("Paste your token (masked characters) : ").strip()
            
            if new_token:
                self._save_clean_config(new_token, instance or "ibm-q/open/main")
                return new_token, instance or "ibm-q/open/main"
            else:
                raise ValueError("Empty token. Abort.")
        else:
            raise ValueError(
                "No IBM Quantum token found and shell is not interactive. "
                "Please set the environment variable QISKIT_IBM_TOKEN."
            )

    def _load_clean_config(self):
        config_file = CONFIG_DIR / "ibm_config.json"
        if config_file.exists():
            try:
                with open(config_file, "r") as f:
                    data = json.load(f)
                    return data.get("token"), data.get("instance")
            except Exception:
                pass
        return None, None

    def _save_clean_config(self, token: str, instance: str):
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config_file = CONFIG_DIR / "ibm_config.json"
        
        data = {"token": token, "instance": instance}
        with open(config_file, "w") as f:
            json.dump(data, f, indent=4)
        print(f"Token saved in : {config_file}\n")

    def _init_service(self, token, instance, service):
        from qiskit_ibm_runtime import QiskitRuntimeService
        if service is not None:
            return service
        kwargs = {"channel": "ibm_quantum"}
        if token:
            kwargs["token"] = token
        if instance:
            kwargs["instance"] = instance
        return QiskitRuntimeService(**kwargs)

    def _init_backend(self, backend_name):
        if backend_name:
            return self._service.backend(backend_name)
        return self._service.least_busy(simulator=False, operational=True)

    # ------------------------------------------------------------------
    # Circuit Translation
    # ------------------------------------------------------------------

    def _to_backend(self, circuit: QCircuit):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter

        native_qc = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        param_map = {}

        def _resolve_param(p):
            if isinstance(p, str):
                if p not in param_map:
                    param_map[p] = Parameter(p)
                return param_map[p]
            return p

        for inst in circuit.instructions:
            p_vals = [_resolve_param(p) for p in inst.params]
            q_args = inst.qubits
            
            gate = inst.gate
            if gate == "h": native_qc.h(*q_args)
            elif gate == "x": native_qc.x(*q_args)
            elif gate == "y": native_qc.y(*q_args)
            elif gate == "z": native_qc.z(*q_args)
            elif gate == "rx": native_qc.rx(p_vals[0], *q_args)
            elif gate == "ry": native_qc.ry(p_vals[0], *q_args)
            elif gate == "rz": native_qc.rz(p_vals[0], *q_args)
            elif gate == "p": native_qc.p(p_vals[0], *q_args)
            elif gate == "cx": native_qc.cx(*q_args)
            elif gate == "cp": native_qc.cp(p_vals[0], *q_args)
            elif gate == "swap": native_qc.swap(*q_args)
            elif gate == "ccx": native_qc.ccx(*q_args)
            elif gate == "mcx": native_qc.mcx(*q_args)
            elif gate == "cswap": native_qc.cswap(*q_args)
            elif gate == "barrier": native_qc.barrier(*q_args)
            elif gate == "measure": native_qc.measure(q_args[0], inst.clbits[0])

        return native_qc, param_map

    # ------------------------------------------------------------------
    # Execution Methods
    # ------------------------------------------------------------------

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        flat_circuit = circuit.flatten()
        native_qc, param_map = self._to_backend(flat_circuit)

        pm = generate_preset_pass_manager(optimization_level=1, backend=self._backend)
        transpiled_qc = pm.run(native_qc)

        return CompiledCircuit(native=transpiled_qc, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        from qiskit_ibm_runtime import SamplerV2 as Sampler

        qiskit_bindings = {
            compiled.param_map[name]: value 
            for name, value in params.items()
        }
        bound_qc = compiled.native.assign_parameters(qiskit_bindings)

        sampler = Sampler(mode=self._backend)
        job = sampler.run([bound_qc], shots=shots)
        result = job.result()

        counts_raw = result[0].data
        reg_name = list(counts_raw.keys())[0]
        raw_counts = counts_raw[reg_name].get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()}

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        if shots <= 0:
            raise ValueError(f"shots must be positive, got {shots}.")

        from qiskit_ibm_runtime import SamplerV2 as Sampler
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        flat_circuit = self._prepare(circuit)
        native_qc, _ = self._to_backend(flat_circuit)

        pm = generate_preset_pass_manager(optimization_level=1, backend=self._backend)
        transpiled = pm.run(native_qc)

        sampler = Sampler(mode=self._backend)
        job = sampler.run([transpiled], shots=shots)
        result = job.result()

        counts_raw = result[0].data
        reg_name = list(counts_raw.keys())[0]
        raw_counts = counts_raw[reg_name].get_counts()
        return {k[::-1]: v for k, v in raw_counts.items()}

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        from qiskit_ibm_runtime import EstimatorV2 as Estimator
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        flat_circuit = self._prepare(circuit)
        native_qc, _ = self._to_backend(flat_circuit)

        pm = generate_preset_pass_manager(optimization_level=1, backend=self._backend)
        transpiled = pm.run(native_qc)

        operator = to_sparse_pauli_op(hamiltonian)
        operator = operator.apply_layout(transpiled.layout)

        estimator = Estimator(mode=self._backend)
        estimator.options.resilience_level = self.resilience_level

        job = estimator.run([(transpiled, operator)])
        result = job.result()

        return float(result[0].data.evs)

    @property
    def backend_name(self) -> str:
        return self._backend.name