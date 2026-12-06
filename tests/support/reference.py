"""
Independent reference simulators used as ground truth by the test-suite.

Nothing here imports a runner: tests compare every runner against these.

Conventions (same as the library):
    - qubit 0 is the leftmost character of a bitstring / Pauli string,
      i.e. the most significant bit of a basis-state index;
    - RX/RY/RZ(t) = exp(-i t/2 P), P(l) = diag(1, e^{il}).
"""

import itertools

import numpy as np

from quantum_or_lib.core.circuit import QCircuit

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}


def pauli_matrix(pauli_str: str) -> np.ndarray:
    """Dense matrix of a Pauli string (qubit 0 = leftmost = most significant)."""
    m = np.array([[1.0 + 0j]])
    for ch in pauli_str:
        m = np.kron(m, PAULI[ch])
    return m


def hamiltonian_matrix(hamiltonian: list) -> np.ndarray:
    """Dense matrix of sum_k coeff_k P_k."""
    return sum(c * pauli_matrix(p) for c, p in hamiltonian)


def expm_hermitian(h: np.ndarray, t: float) -> np.ndarray:
    """exp(-i t H) for Hermitian H."""
    w, v = np.linalg.eigh(h)
    return v @ np.diag(np.exp(-1j * t * w)) @ v.conj().T


def _rot(p: str, t: float) -> np.ndarray:
    return np.cos(t / 2) * PAULI["I"] - 1j * np.sin(t / 2) * PAULI[p]


H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _one_qubit(gate: str, params) -> np.ndarray:
    if gate == "h":
        return H
    if gate in ("x", "y", "z"):
        return PAULI[gate.upper()]
    if gate == "rx":
        return _rot("X", params[0])
    if gate == "ry":
        return _rot("Y", params[0])
    if gate == "rz":
        return _rot("Z", params[0])
    if gate == "p":
        return np.diag([1, np.exp(1j * params[0])])
    raise KeyError(gate)


def statevector(circuit: QCircuit, params: dict | None = None) -> np.ndarray:
    """
    Exact statevector of `circuit` started from |0...0>.

    Measurements and barriers are ignored. mcx ancillas are ignored (the gate
    is applied as an ideal multi-controlled X).
    """
    flat = circuit.flatten()
    if params:
        flat = flat.bind(params)
    n = flat.num_qubits
    psi = np.zeros([2] * n, dtype=complex)
    psi[(0,) * n] = 1.0

    def apply(mat, qubits):
        nonlocal psi
        k = len(qubits)
        mat = mat.reshape([2] * (2 * k))
        psi = np.tensordot(mat, psi, axes=(list(range(k, 2 * k)), list(qubits)))
        psi = np.moveaxis(psi, list(range(k)), list(qubits))

    def controlled(target_mat, controls, targets):
        """Matrix of a gate applied to `targets` when all `controls` are 1."""
        k = len(controls) + len(targets)
        dim = 2**k
        m = np.eye(dim, dtype=complex)
        t = len(targets)
        block = slice(dim - 2**t, dim)
        m[block, block] = target_mat
        return m, list(controls) + list(targets)

    for inst in flat.instructions:
        g, qs = inst.gate, inst.qubits
        ps = [float(p) for p in inst.params]
        if g in ("measure", "barrier"):
            continue
        if g in ("h", "x", "y", "z", "rx", "ry", "rz", "p"):
            apply(_one_qubit(g, ps), qs)
        elif g == "cx":
            apply(*controlled(PAULI["X"], qs[:1], qs[1:]))
        elif g == "cp":
            apply(*controlled(np.diag([1, np.exp(1j * ps[0])]), qs[:1], qs[1:]))
        elif g == "ccx":
            apply(*controlled(PAULI["X"], qs[:2], qs[2:]))
        elif g == "swap":
            sw = np.eye(4)[[0, 2, 1, 3]]
            apply(sw.astype(complex), qs)
        elif g == "cswap":
            sw = np.eye(4)[[0, 2, 1, 3]]
            apply(*controlled(sw.astype(complex), qs[:1], qs[1:3]))
        elif g == "mcx":
            k = int(ps[0])
            apply(*controlled(PAULI["X"], qs[:k], qs[k : k + 1]))
        else:
            raise KeyError(f"reference simulator: unknown gate {g!r}")
    return psi.reshape(-1)


def probabilities(circuit: QCircuit, params: dict | None = None) -> np.ndarray:
    """Basis-state probabilities over all qubits (index = bitstring, qubit 0 MSB)."""
    return np.abs(statevector(circuit, params)) ** 2


def measured_distribution(circuit: QCircuit, params: dict | None = None) -> dict:
    """
    Exact distribution of the classical register, keyed like runner counts:
    one character per classical bit, clbit 0 leftmost.
    """
    flat = circuit.flatten()
    meas = [(i.qubits[0], i.clbits[0]) for i in flat.instructions if i.gate == "measure"]
    n, nc = flat.num_qubits, flat.num_clbits
    out: dict[str, float] = {}
    for idx, p in enumerate(probabilities(circuit, params)):
        if p < 1e-15:
            continue
        bits = format(idx, f"0{n}b")
        cl = ["0"] * nc
        for q, c in meas:
            cl[c] = bits[q]
        key = "".join(cl)
        out[key] = out.get(key, 0.0) + p
    return out


def expectation(circuit: QCircuit, hamiltonian: list, params: dict | None = None) -> float:
    """Exact <psi|H|psi>."""
    psi = statevector(circuit, params)
    return float(np.real(np.vdot(psi, hamiltonian_matrix(hamiltonian) @ psi)))


def tvd(counts: dict, distribution: dict) -> float:
    """Total-variation distance between sampled counts and an exact distribution."""
    total = sum(counts.values())
    keys = set(counts) | set(distribution)
    return 0.5 * sum(abs(counts.get(k, 0) / total - distribution.get(k, 0.0)) for k in keys)


# ---------------------------------------------------------------------------
# Classical (basis-state) simulator for reversible circuits
# ---------------------------------------------------------------------------

_CLASSICAL = {"x", "cx", "ccx", "mcx", "swap", "cswap", "barrier", "measure"}


def classical_run(circuit: QCircuit, bits: list[int]) -> list[int]:
    """
    Run a reversible circuit (x/cx/ccx/mcx/swap/cswap only) on a basis state.

    Args:
        circuit: circuit made only of classical reversible gates.
        bits:    initial value of every qubit (list of 0/1, index = qubit).

    Returns:
        Final value of every qubit.
    """
    b = list(bits)
    for inst in circuit.flatten().instructions:
        g, qs = inst.gate, inst.qubits
        if g not in _CLASSICAL:
            raise ValueError(f"classical_run: non-classical gate {g!r}")
        if g == "x":
            b[qs[0]] ^= 1
        elif g == "cx":
            b[qs[1]] ^= b[qs[0]]
        elif g == "ccx":
            b[qs[2]] ^= b[qs[0]] & b[qs[1]]
        elif g == "mcx":
            k = int(float(inst.params[0]))
            b[qs[k]] ^= int(all(b[q] for q in qs[:k]))
        elif g == "swap":
            b[qs[0]], b[qs[1]] = b[qs[1]], b[qs[0]]
        elif g == "cswap":
            if b[qs[0]]:
                b[qs[1]], b[qs[2]] = b[qs[2]], b[qs[1]]
    return b


def write_int(bits: list[int], register, value: int) -> None:
    """Write `value` into `register` (LSB at register[0], library convention)."""
    for i, q in enumerate(register):
        bits[q] = (value >> i) & 1


def read_int(bits: list[int], register) -> int:
    """Read the integer stored in `register` (LSB at register[0])."""
    return sum(bits[q] << i for i, q in enumerate(register))


def all_values(n_bits: int):
    """All integers representable on n_bits."""
    return range(2**n_bits)


def product(*ranges):
    return itertools.product(*ranges)
