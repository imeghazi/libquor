"""
quantum_or_lib/runners/_hamiltonian.py

Shared Hamiltonian conversion utilities used by all runners.
Not part of the public API.

Converts our internal (coefficient, pauli_str) list representation
into backend-specific Hamiltonian objects.
"""


def to_sparse_pauli_op(hamiltonian: list):
    """
    Converts a list of (coefficient, pauli_str) tuples to a Qiskit SparsePauliOp.

    Args:
        hamiltonian: list of (float, str) tuples.
                     Each str contains only 'I', 'X', 'Y', 'Z',
                     length must equal the number of qubits.

    Returns:
        qiskit.quantum_info.SparsePauliOp instance (labels reversed to
        Qiskit's little-endian order).
    """
    from qiskit.quantum_info import SparsePauliOp

    # Our convention: character i acts on qubit i (qubit 0 leftmost).
    # Qiskit labels are little-endian (qubit 0 rightmost), so reverse.
    paulis = [p[::-1] for _, p in hamiltonian]
    coeffs = [c for c, _ in hamiltonian]
    return SparsePauliOp(paulis, coeffs=coeffs)


def expectation_from_counts(counts: dict, hamiltonian: list) -> float:
    """
    Estimates the expectation value ⟨H⟩ from measurement counts using
    the diagonal Z terms only (for shot-based estimation).

    Each bitstring is scored against the Hamiltonian's Z-type terms:
    ⟨Z_i⟩ ≈ (count('0') - count('1')) / total_shots for qubit i.

    Args:
        counts:      dict of bitstring -> occurrence count.
        hamiltonian: list of (coefficient, pauli_str) tuples.

    Returns:
        Estimated expectation value as a float.

    Raises:
        ValueError: if a term contains 'X' or 'Y': Z-basis counts cannot
                    estimate it (use an exact / estimator-based expectation).
    """
    for _, pauli_str in hamiltonian:
        if "X" in pauli_str or "Y" in pauli_str:
            raise ValueError(
                f"Cannot estimate non-diagonal term {pauli_str!r} from Z-basis "
                f"counts; use a runner with an exact expectation value."
            )

    total = sum(counts.values())
    if total == 0:
        return 0.0

    energy = 0.0
    for coeff, pauli_str in hamiltonian:
        # Only Z-type terms contribute to diagonal expectation from counts
        z_indices = [i for i, p in enumerate(pauli_str) if p == "Z"]
        if not z_indices:
            # Identity term — contributes coeff directly
            energy += coeff
            continue

        term_exp = 0.0
        for bitstring, count in counts.items():
            # Parity of the Z-qubit values: +1 if even number of |1⟩, -1 if odd
            parity = 1
            for idx in z_indices:
                if idx < len(bitstring) and bitstring[idx] == "1":
                    parity *= -1
            term_exp += parity * count

        energy += coeff * (term_exp / total)

    return energy
