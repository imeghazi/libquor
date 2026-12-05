"""
quantum_or_lib/ansatzes/ry_brickwork.py

RY Brickwork Ansatz — a layered circuit of RY rotations
and brickwork CX entanglement, generic across problems and hardware.

Structure of one layer:
    1. RY(theta[i]) on every qubit
    2. CX on even pairs  (0,1), (2,3), ...
    3. CX on odd pairs   (1,2), (3,4), ...

This pattern is repeated for p layers, each with its own set of parameters.

Total parameters required: num_qubits * p

Public API:
    ry_brickwork_ansatz(qc, theta, num_qubits, p)   in-place
"""

import numpy as np
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.circuit import Parameter


def ry_brickwork_ansatz(
    qc: QCircuit,
    theta: np.ndarray,
    num_qubits: int,
    p: int,
):
    """
    Applies a p-layer hardware efficient ansatz in place.

    Each layer consists of RY rotations on all qubits followed by
    a brickwork CX entanglement pattern (even pairs, then odd pairs).
    The first RY layer uses theta[0..n-1], each subsequent layer uses
    the next n parameters.

    Args:
        qc:         QCircuit to append gates to.
        theta:      parameter array of length num_qubits * p.
        num_qubits: number of qubits in the register.
        p:          number of ansatz layers.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if len(theta) != num_qubits * p.
        ValueError: if p <= 0.
        ValueError: if num_qubits <= 0.
    """
    if p <= 0:
        raise ValueError(f"Number of layers p must be positive, got {p}.")
    if num_qubits <= 0:
        raise ValueError(f"num_qubits must be positive, got {num_qubits}.")
    expected = num_qubits * p
    if len(theta) != expected:
        raise ValueError(
            f"theta must have exactly num_qubits * p = {expected} parameters, "
            f"got {len(theta)}."
        )

    for layer in range(p):
        offset = layer * num_qubits

        # RY rotation layer
        for i in range(num_qubits):
            qc.ry(theta[offset + i], i)

        # Brickwork entanglement — skip on last layer (no entanglement after final RY)
        if layer < p - 1:
            for i in range(0, num_qubits - 1, 2):  # even pairs
                qc.cx(i, i + 1)
            for i in range(1, num_qubits - 1, 2):  # odd pairs
                qc.cx(i, i + 1)
