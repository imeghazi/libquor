from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library.standard_gates import RYGate
import numpy as np


def z_i(
    qc: QuantumCircuit,
    angle: float,
    gamma: float,
    norm_coef: float,
    q_1,
    q_2=None,
    q_3=None,
):
    if q_2 is None and q_3 is None:
        qc.rz(angle * gamma * norm_coef * 2, q_1)
    elif q_3 is None:
        qc.cx(q_1, q_2)
        qc.rz(angle * gamma * norm_coef * 2, q_2)
        qc.cx(q_1, q_2)
    else:
        qc.cx(q_1, q_2)
        qc.cx(q_2, q_3)
        qc.rz(angle * gamma * norm_coef * 2, q_3)
        qc.cx(q_2, q_3)
        qc.cx(q_1, q_2)


######################## ANSTAZ ################################


def p_layer_ansatz(theta: np.array, q_reg: QuantumRegister, p: int) -> QuantumCircuit:
    # if len(theta != p * len(QuantumRegister)):
    #    raise ValueError(
    #        f"Wrong number of theta, {len(theta)} given and {p * len(QuantumRegister)} needed."
    #    )
    qc = QuantumCircuit(q_reg, name="ansatz")
    for i in range(len(q_reg)):
        qc.ry(theta[i], q_reg[i])

    for j in range(p - 1):
        for i in range(0, len(q_reg) - 1, 2):
            qc.cx(q_reg[i], q_reg[i + 1])
        for i in range(1, len(q_reg) - 1, 2):
            qc.cx(q_reg[i], q_reg[i + 1])
        for i in range(len(q_reg)):
            qc.ry(theta[i + len(q_reg)], q_reg[i])

    return qc


def lorenzo_ansatz_4(theta: np.array, q_reg: QuantumRegister, p: int):
    qc = QuantumCircuit(q_reg, name="ansatz")

    qc.ry(theta[0], q_reg[0])
    qc.cry(theta[1], q_reg[0], q_reg[1])
    qc.x(q_reg[0])
    qc.cx(q_reg[0], q_reg[1])
    qc.x(q_reg[0])

    for i in range(2, len(q_reg)):
        qc.ry(theta[i], q_reg[i])
    return qc


def lorenzo_ansatz_8(theta: np.array, q_reg: QuantumRegister, p: int):
    qc = QuantumCircuit(q_reg, name="ansatz")

    qc.ry(2 * np.arccos(theta[0]), 0)
    qc.x(0)
    qc.cry(2 * np.arccos(theta[1]), 0, 1)
    qc.x(0)
    qc.cry(2 * np.arccos(theta[2]), 0, 1)
    qc.cry(2 * np.arccos(theta[2]), 1, 2)
    qc.x(1)
    qc.append(RYGate(2 * np.arccos(theta[2])).control(2), [0, 1, 2])
    qc.x(0)
    qc.ccx(0, 1, 2)
    qc.x(1)
    qc.x(0)

    for i in range(3, len(q_reg)):
        qc.ry(theta[i], q_reg[i])
    return qc


def create_qc(
    theta: np.array, nb_qubits: int, p: int, ansatz=p_layer_ansatz
) -> QuantumCircuit:
    q_reg = QuantumRegister(nb_qubits, "q")
    c_reg = ClassicalRegister(nb_qubits, "c")

    qc = QuantumCircuit(q_reg, c_reg)
    an = ansatz(theta, q_reg, p)
    qc.append(an, q_reg)
    qc.measure(q_reg, c_reg)
    return qc
