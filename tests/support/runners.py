"""
Registry of the runners the test-suite knows how to build.

Each runner lives behind an optional extra, and some extras cannot share an
environment (matcha needs qiskit<2, ibm needs qiskit>=2), so every spec says
which module must be importable and which extra provides it. CI installs one
extra per job and selects the matching runners with --runners.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RunnerSpec:
    """
    name:           id used on the command line (--runners=aer,myqlm).
    extra:          pyproject extra that provides the backend.
    requires:       modules that must be importable.
    factory:        zero-argument callable building the runner.
    exact_expval:   expectation_value_compiled is exact (statevector/analytic);
                    False means it is estimated from shots.
    nondiagonal:    expectation_value_compiled supports X/Y terms.
    max_qubits:     largest circuit the backend accepts in the test-suite.
    shots:          shots per sampling test (lower for slow samplers).
    """

    name: str
    extra: str
    requires: tuple[str, ...]
    factory: Callable
    exact_expval: bool = True
    nondiagonal: bool = True
    max_qubits: int = 20
    shots: int = 20_000

    def available(self) -> bool:
        return all(importlib.util.find_spec(m) is not None for m in self.requires)

    @property
    def expval_tol(self) -> float:
        return 1e-8 if self.exact_expval else 0.08

    @property
    def tvd_tol(self) -> float:
        """Sampling tolerance: ~4x the expected TVD for <= 32 outcomes."""
        return 0.04 * (20_000 / self.shots) ** 0.5


def _numpy():
    from quantum_or_lib.runners.numpy_runner import NumpyFastRunner

    return NumpyFastRunner()


def _numpy_sparse():
    from quantum_or_lib.runners.numpy_runner import NumpyFastRunner

    return NumpyFastRunner(sparse=True)


def _aer(**kwargs):
    def build():
        from quantum_or_lib.runners.aer_runner import AerRunner

        return AerRunner(seed=1234, **kwargs)

    return build


def _myqlm():
    from quantum_or_lib.runners.myqlm_runner import MyQlmRunner

    return MyQlmRunner()


def _pennylane():
    from quantum_or_lib.runners.pennylane_runner import PennyLaneRunner

    return PennyLaneRunner()


def _ibm_fake():
    """IBMRunner on a local, noise-free model of a 16-qubit IBM device (no account)."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

    from quantum_or_lib.runners.ibm_runner import IBMRunner

    backend = AerSimulator.from_backend(FakeGuadalupeV2(), noise_model=None, seed_simulator=1234)
    return IBMRunner(backend_name=backend)


def _matcha():
    from quantum_or_lib.runners.matcha_runner import MatchaRunner

    return MatchaRunner()


RUNNERS: dict[str, RunnerSpec] = {
    s.name: s
    for s in [
        RunnerSpec("numpy", "core", ("numpy",), _numpy),
        # NumpyFastRunner forced on its sparse statevector path.
        RunnerSpec("numpy_sparse", "core", ("numpy",), _numpy_sparse),
        RunnerSpec("aer", "qiskit", ("qiskit_aer",), _aer()),
        RunnerSpec("aer_mps", "qiskit", ("qiskit_aer",), _aer(method="matrix_product_state")),
        RunnerSpec(
            "aer_shots", "qiskit", ("qiskit_aer",), _aer(use_shots_for_expval=True),
            exact_expval=False, nondiagonal=False,
        ),
        # PyLinalg re-simulates the circuit once per shot when it contains
        # measure gates, so sampling is slow: fewer shots.
        RunnerSpec("myqlm", "myqlm", ("qat",), _myqlm, shots=4_000),
        RunnerSpec("pennylane", "pennylane", ("pennylane",), _pennylane),
        RunnerSpec(
            "ibm", "ibm", ("qiskit_ibm_runtime", "qiskit_aer"), _ibm_fake,
            exact_expval=False, max_qubits=16,
        ),
        # qtealeaves draws projective-measurement shots one by one in Python
        # (~1 ms per shot): fewer shots, as for myqlm.
        RunnerSpec(
            "matcha", "matcha", ("qmatchatea", "qtealeaves"), _matcha,
            exact_expval=False, nondiagonal=False, shots=4_000,
        ),
    ]
}
