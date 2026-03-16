import mylib.libclassic as clib
from qiskit import QuantumCircuit, QuantumRegister


def n_cnot(circuit, controls, ancillas, target):
    n = len(controls)
    if n == 1:
        circuit.cx(controls[0], target)
    elif n == 2:
        circuit.ccx(controls[0], controls[1], target)
    else:
        circuit.ccx(controls[0], controls[1], ancillas[0])
        for i in range(2, n):
            circuit.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
        circuit.cx(ancillas[n - 2], target)
        for i in range(n - 1, 1, -1):
            circuit.ccx(controls[i], ancillas[i - 2], ancillas[i - 1])
        circuit.ccx(controls[0], controls[1], ancillas[0])


def n_cz(qc, controls, target, ancillas, mode):
    qc.h(target)
    qc.mcx(controls, target, ancillas, mode)
    qc.h(target)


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
