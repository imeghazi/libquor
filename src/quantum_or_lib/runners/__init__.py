"""
quantum_or_lib/runners/

Circuit execution backends.

Available runners:
    AerRunner    — Qiskit Aer local simulator (statevector or qasm)
    IBMRunner    — IBM Quantum real hardware via qiskit_ibm_runtime
    MatchaRunner — Quantum Matcha Tea MPS/TTN tensor network simulator

All runners implement:
    execute(circuit, shots)                         -> dict[str, int]
    expectation_value(circuit, hamiltonian)         -> float
    filtered_expectation_value(circuit, H, order)   -> float  (optional, FVQE only)
"""

from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit, Counts
from quantum_or_lib.runners.aer_runner import AerRunner
from quantum_or_lib.runners.ibm_runner import IBMRunner
from quantum_or_lib.runners.matcha_runner import MatchaRunner
from quantum_or_lib.runners.numpy_runner import NumpyFastRunner
from quantum_or_lib.runners.myqlm_runner import MyQlmRunner
from quantum_or_lib.runners.pennylane_runner import PennyLaneRunner



__all__ = ["BaseRunner", "CompiledCircuit", "Counts", "AerRunner", "IBMRunner", "MatchaRunner", "NumpyFastRunner", "MyQlmRunner", "PennyLaneRunner"]
