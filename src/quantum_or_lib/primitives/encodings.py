"""
quantum_or_lib/primitives/encodings.py

Classical-to-quantum register encoding primitives.

These functions load classical integer values into quantum registers
using X and MCX gates. They are the building blocks for oracle
construction in Grover search and quantum table lookups.

Encoding convention: LSB first (qubit 0 holds the least significant bit).

Public API:
    encode(qc, v, q)                    load v into register q
    controlled_encode(qc, ctrl, v, q)   controlled load of v into q
    mark_basis_state(qc, v, q)          flip qubits where v has a 0 bit (for oracle selection)
    unmark_basis_state(qc, v, q)        inverse of mark_basis_state
    load_value(qc, value, index, out, ancillas)   MCX-based conditional value load
    encode_vector(vector, n_index, n_value, backend)      standalone vector encoding circuit
    encode_2d_matrix(matrix, n_index, n_value, backend)   standalone matrix encoding circuit
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.utils.bits import bitfield, complement
from quantum_or_lib.arithmetic._validation import (
    check_non_empty,
    check_ancillas_for_mcx,
)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _to_bits(v: int, n: int) -> list:
    """
    Converts integer v to a zero-padded LSB-first bit list of length n.

    Args:
        v: non-negative integer to convert.
        n: target register width in qubits.

    Returns:
        List of n integers (0 or 1), LSB at index 0.

    Raises:
        ValueError: if v requires more than n bits.
    """
    bits = bitfield(v)
    bits.reverse()  # LSB first
    if len(bits) > n:
        raise ValueError(
            f"Value {v} requires {len(bits)} bits but register has only {n} qubits."
        )
    complement(bits, n)
    return bits


# ---------------------------------------------------------------------------
# Basic encoding
# ---------------------------------------------------------------------------


def encode(qc: QCircuit, v: int, q: list):
    """
    Encodes integer v into qubit register q.
    Applies X on qubit i wherever bit i of v is 1.

    Args:
        qc: QCircuit to append gates to.
        v:  non-negative integer value to encode.
        q:  target qubit register (list of qubits), LSB at index 0.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if q is empty.
        ValueError: if v requires more bits than len(q).
    """
    check_non_empty(q, "q")
    bits = _to_bits(v, len(q))
    for b in range(len(q)):
        if bits[b] == 1:
            qc.x(q[b])


def controlled_encode(qc: QCircuit, ctrl, v: int, q: list):
    """
    Controlled encoding of integer v into qubit register q.
    If ctrl=1: applies CX on qubit i wherever bit i of v is 1.

    Args:
        qc:   QCircuit to append gates to.
        ctrl: control qubit.
        v:    non-negative integer value to encode.
        q:    target qubit register (list of qubits), LSB at index 0.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if q is empty.
        ValueError: if v requires more bits than len(q).
    """
    check_non_empty(q, "q")
    bits = _to_bits(v, len(q))
    for b in range(len(q)):
        if bits[b] == 1:
            qc.cx(ctrl, q[b])


# ---------------------------------------------------------------------------
# Basis state marking (used for oracle index selection)
# ---------------------------------------------------------------------------


def mark_basis_state(qc: QCircuit, v: int, q: list):
    """
    Marks a basis state for oracle selection by flipping qubits where
    bit i of v is 0. After this call, the state |v⟩ maps to |11...1⟩,
    making it selectable by an MCX gate.

    This is NOT the inverse of encode — it is a different operation
    used to select a specific computational basis state in an oracle.

    Args:
        qc: QCircuit to append gates to.
        v:  integer index of the basis state to mark.
        q:  qubit register representing the index, LSB at index 0.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if q is empty.
        ValueError: if v requires more bits than len(q).
    """
    check_non_empty(q, "q")
    bits = _to_bits(v, len(q))
    for b in range(len(q)):
        if bits[b] == 0:
            qc.x(q[b])


def unmark_basis_state(qc: QCircuit, v: int, q: list):
    """
    Inverse of mark_basis_state. Restores the index register after
    oracle selection. Identical circuit to mark_basis_state since
    X gates are self-inverse.

    Args:
        qc: QCircuit to append gates to.
        v:  integer index of the basis state to unmark.
        q:  qubit register representing the index, LSB at index 0.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if q is empty.
        ValueError: if v requires more bits than len(q).
    """
    mark_basis_state(qc, v, q)


# ---------------------------------------------------------------------------
# Conditional value loading (quantum table lookup)
# ---------------------------------------------------------------------------


def load_value(
    qc: QCircuit,
    value: int,
    index: list,
    out: list,
    ancillas: list = None,
):
    """
    Conditionally loads a classical integer value into the output register,
    controlled on the index register being in the all-ones state.

    Typically called between mark_basis_state / unmark_basis_state to
    implement a quantum table lookup: for each table entry (i, val),
    mark index i, load val, unmark index i.

    Args:
        qc:       QCircuit to append gates to.
        value:    classical integer value to load into out.
        index:    control register (index qubits), must be in |1...1⟩
                  state for the load to fire.
        out:      output register where value bits are written.
        ancillas: ancilla qubits for MCX decomposition.
                  Required if len(index) > 2.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if index or out is empty.
        ValueError: if value requires more bits than len(out).
        ValueError: if not enough ancillas for MCX decomposition.
    """
    check_non_empty(index, "index")
    check_non_empty(out, "out")
    check_ancillas_for_mcx(index, ancillas)

    bits = _to_bits(value, len(out))
    for i in range(len(out)):
        if bits[i] == 1:
            qc.mcx(index, out[i], ancillas)


# ---------------------------------------------------------------------------
# Standalone circuit factories
# ---------------------------------------------------------------------------


def encode_vector(
    vector: list,
    n_index: int,
    n_value: int,
    backend: str = "pytket",
    ancillas: list = None,
    name: str = "VectorEnc",
) -> QCircuit:
    """
    Builds a standalone quantum circuit that encodes a 1D classical vector
    as a quantum lookup table: |i⟩|0⟩ → |i⟩|vector[i]⟩

    Qubit layout: [index(n_index), value(n_value)]

    Args:
        vector:    list of non-negative integer values to encode.
        n_index:   number of qubits for the index register.
                   Must satisfy 2^n_index >= len(vector).
        n_value:   number of qubits for the value register.
                   Must satisfy 2^n_value > max(vector).
        backend:   target backend, 'pytket' (default) or 'qiskit'.
        ancillas:  ancilla qubits for MCX decomposition (external, not in circuit).
                   Required if n_index > 2.
        name:      circuit name.

    Returns:
        QCircuit with n_index + n_value qubits.

    Raises:
        ValueError: if vector is empty.
        ValueError: if n_index or n_value <= 0.
        ValueError: if 2^n_index < len(vector).
    """
    if not vector:
        raise ValueError("vector must not be empty.")
    if n_index <= 0 or n_value <= 0:
        raise ValueError("n_index and n_value must be positive.")
    if 2**n_index < len(vector):
        raise ValueError(
            f"n_index={n_index} can address at most {2**n_index} entries "
            f"but vector has {len(vector)} elements."
        )

    qc = QCircuit(n_index + n_value, backend=backend, name=name)
    index = list(range(n_index))
    out = list(range(n_index, n_index + n_value))

    for i, val in enumerate(vector):
        mark_basis_state(qc, i, index)
        load_value(qc, val, index, out, ancillas)
        unmark_basis_state(qc, i, index)

    return qc


def encode_2d_matrix(
    matrix: list,
    n_index: int,
    n_value: int,
    backend: str = "pytket",
    ancillas: list = None,
    name: str = "MatrixEnc",
) -> QCircuit:
    """
    Builds a standalone quantum circuit that encodes a 2D classical matrix
    as a quantum lookup table: |i⟩|j⟩|0⟩ → |i⟩|j⟩|matrix[i][j]⟩

    Both row and column indices use the same number of qubits (n_index).
    Qubit layout: [row_index(n_index), col_index(n_index), value(n_value)]

    Args:
        matrix:    2D list of non-negative integer values.
                   Must be square (len(matrix) == len(matrix[0])).
        n_index:   number of qubits per index register (row and column).
                   Must satisfy 2^n_index >= len(matrix).
        n_value:   number of qubits for the value register.
                   Must satisfy 2^n_value > max value in matrix.
        backend:   target backend, 'pytket' (default) or 'qiskit'.
        ancillas:  ancilla qubits for MCX decomposition (external, not in circuit).
                   Required if 2 * n_index > 2.
        name:      circuit name.

    Returns:
        QCircuit with 2 * n_index + n_value qubits.

    Raises:
        ValueError: if matrix is empty.
        ValueError: if n_index or n_value <= 0.
        ValueError: if 2^n_index < len(matrix).
    """
    if not matrix or not matrix[0]:
        raise ValueError("matrix must not be empty.")
    if n_index <= 0 or n_value <= 0:
        raise ValueError("n_index and n_value must be positive.")
    if 2**n_index < len(matrix):
        raise ValueError(
            f"n_index={n_index} can address at most {2**n_index} rows "
            f"but matrix has {len(matrix)} rows."
        )

    qc = QCircuit(2 * n_index + n_value, backend=backend, name=name)
    row_index = list(range(n_index))
    col_index = list(range(n_index, 2 * n_index))
    out = list(range(2 * n_index, 2 * n_index + n_value))
    full_index = row_index + col_index

    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            mark_basis_state(qc, i, row_index)
            mark_basis_state(qc, j, col_index)
            load_value(qc, val, full_index, out, ancillas)
            unmark_basis_state(qc, i, row_index)
            unmark_basis_state(qc, j, col_index)

    return qc
