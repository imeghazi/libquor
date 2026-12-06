"""
quantum_or_lib/primitives/pauli_evolution.py

Time evolution exp(-i * t * H) of a Hamiltonian given as Pauli terms.

    H = sum_k coeff_k * P_k

Each P_k is a Pauli string over 'I', 'X', 'Y', 'Z' (one character per qubit,
qubit 0 leftmost), the representation used by QAOAMixin.

Every single-term exponential exp(-i * t * coeff * P) is rendered exactly:

    1. change basis so P becomes a Z string (H for X, RX(pi/2) for Y),
    2. compute the parity of the active qubits with a CNOT ladder,
    3. apply RZ(2 * coeff * t) on the last active qubit,
    4. undo the ladder and the basis change.

For weight 1-3 Z strings this is the same circuit as primitives.phase.z_i.

The full evolution is the ordered product of the term exponentials. It is
exact when all terms pairwise commute (e.g. any diagonal cost Hamiltonian, the
X mixer, a single XX+YY pair). Otherwise it is one first-order Trotter step;
use commutes() / first_noncommuting_pair() to check.
"""

import math

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter

PAULI_CHARS = frozenset("IXYZ")


def validate_pauli_terms(hamiltonian: list, num_qubits: int, label: str = "Hamiltonian"):
    """
    Check that every term is a (coeff, pauli_str) pair with a valid string.

    Args:
        hamiltonian: list of (coeff, pauli_str) terms.
        num_qubits:  expected length of every Pauli string.
        label:       name used in error messages.

    Raises:
        ValueError: on a malformed term, a bad character or a wrong length.
    """
    for k, term in enumerate(hamiltonian):
        if len(term) != 2:
            raise ValueError(
                f"{label} term {k} must be (coeff, pauli_str), got {term!r}."
            )
        _, pauli_str = term
        if not isinstance(pauli_str, str) or not set(pauli_str) <= PAULI_CHARS:
            raise ValueError(
                f"{label} term {k}: {pauli_str!r} is not a Pauli string over 'IXYZ'."
            )
        if len(pauli_str) != num_qubits:
            raise ValueError(
                f"{label} term {k}: {pauli_str!r} has length {len(pauli_str)}, "
                f"expected {num_qubits}."
            )


def commutes(p: str, q: str) -> bool:
    """
    Whether two Pauli strings commute: true iff they differ on an even number
    of positions where both are non-identity.
    """
    anti = sum(1 for a, b in zip(p, q) if a != "I" and b != "I" and a != b)
    return anti % 2 == 0


def first_noncommuting_pair(hamiltonian: list) -> tuple[str, str] | None:
    """
    Return the first pair of Pauli strings that do not commute, or None if the
    evolution of `hamiltonian` is exact.
    """
    paulis = [p for _, p in hamiltonian]
    for i in range(len(paulis)):
        for j in range(i + 1, len(paulis)):
            if not commutes(paulis[i], paulis[j]):
                return paulis[i], paulis[j]
    return None


def is_diagonal(hamiltonian: list) -> bool:
    """True if every term is made only of 'I' and 'Z' (diagonal in the Z basis)."""
    return all(set(p) <= {"I", "Z"} for _, p in hamiltonian)


def pauli_term_evolution(
    qc: QCircuit, coeff: float, pauli_str: str, t: Parameter | float
) -> None:
    """
    Append exp(-i * t * coeff * P) for one Pauli string P, exactly.

    Identity strings are a global phase and append nothing.

    Args:
        qc:        circuit modified in place.
        coeff:     real coefficient of the term.
        pauli_str: Pauli string, length qc.num_qubits.
        t:         evolution time / QAOA angle (symbolic or numeric).
    """
    active = [(i, ch) for i, ch in enumerate(pauli_str) if ch != "I"]
    if not active:
        return

    qubits = [i for i, _ in active]

    for i, ch in active:
        if ch == "X":
            qc.h(i)
        elif ch == "Y":
            qc.rx(math.pi / 2, i)

    for a, b in zip(qubits, qubits[1:]):
        qc.cx(a, b)

    # RZ(theta) = exp(-i theta/2 Z)  ->  theta = 2 * coeff * t
    qc.rz(t * (2.0 * coeff), qubits[-1])

    for a, b in reversed(list(zip(qubits, qubits[1:]))):
        qc.cx(a, b)

    for i, ch in active:
        if ch == "X":
            qc.h(i)
        elif ch == "Y":
            qc.rx(-math.pi / 2, i)


def pauli_evolution(qc: QCircuit, hamiltonian: list, t: Parameter | float) -> None:
    """
    Append prod_k exp(-i * t * coeff_k * P_k), in the order of `hamiltonian`.

    Equal to exp(-i * t * H) when the terms pairwise commute; otherwise a
    first-order Trotter step.

    Args:
        qc:          circuit modified in place.
        hamiltonian: list of (coeff, pauli_str) terms.
        t:           evolution time / QAOA angle (symbolic or numeric).
    """
    for coeff, pauli_str in hamiltonian:
        pauli_term_evolution(qc, coeff, pauli_str, t)
