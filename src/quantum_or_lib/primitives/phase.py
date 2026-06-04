"""
quantum_or_lib/primitives/phase.py

Phase rotation primitives used in QAOA cost operators.
All angles in RADIANS.
"""

from quantum_or_lib.core.circuit import QCircuit, Parameter


def z_i(
    circuit: QCircuit,
    angle: float,
    gamma: Parameter,
    norm_coef: float,
    q_1,
    q_2=None,
    q_3=None,
):
    """
    Apply a ZZ...Z phase rotation, used to encode edge/hyperedge weights
    in a QAOA cost Hamiltonian.

    - 1 qubit  → single Rz on q_1
    - 2 qubits → CX-Rz-CX on (q_1, q_2)
    - 3 qubits → CX-CX-Rz-CX-CX on (q_1, q_2, q_3)

    angle, gamma, norm_coef: floats, combined as: 2 * angle * gamma * norm_coef
    All angles in RADIANS.
    """
    scalar = angle * norm_coef * 2

    if isinstance(gamma, str):
        effective_angle = (gamma, scalar)
    else:
        effective_angle = gamma * scalar

    if q_2 is None and q_3 is None:
        circuit.rz(effective_angle, q_1)

    elif q_3 is None:
        circuit.cx(q_1, q_2)
        circuit.rz(effective_angle, q_2)
        circuit.cx(q_1, q_2)

    else:
        circuit.cx(q_1, q_2)
        circuit.cx(q_2, q_3)
        circuit.rz(effective_angle, q_3)
        circuit.cx(q_2, q_3)
        circuit.cx(q_1, q_2)


def mcz(circuit: QCircuit, controls: list, target, ancillas: list):
    """
    n-controlled Z gate.
    Implemented as H · n_cnot · H (CZ = H·CX·H on target).

    Note: the original code had a 'mode' parameter for Qiskit's mcx.
    We drop that here since mcx is now decomposed internally in QCircuit.
    """
    circuit.h(target)
    circuit.mcx(controls, target, ancillas)
    circuit.h(target)
