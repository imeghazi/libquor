from qiskit import QuantumCircuit
import mylib.libquantumtools as qtools
import numpy as np


def uniform_superpostion(qc, q_var_reg):
    for i in range(len(q_var_reg)):
        qc.h(q_var_reg[i])


def uniform_superpostion_three(qc, q_var_reg):
    for i in range(len(q_var_reg) - 1):
        qc.ry(2 * np.arccos(np.sqrt(2 / 3)), q_var_reg[i][0])
        qc.x(q_var_reg[i][0])
        qc.cry(2 * np.arccos(np.sqrt(1 / 2)), q_var_reg[i][0], q_var_reg[i][1])
        qc.x(q_var_reg[i][0])

    qc.h(q_var_reg[-1])


def input_state(
    q_var_reg,
    q_anc_reg,
    q_fout,
    c_reg,
    name,
    ansatz=uniform_superpostion,
):
    """Set register to start state for grover algorithm

    Args:
        q_var_reg ([quantumRegister]): decision variables
        q_anc_reg ([quantumRegister]): every qubits needed in the circuit
        q_fout (quantumRegister): one qubits set at |-> needed for grover
        c_reg (classicalRegister): read out register for decision variables
        name (str): _description_

    Returns:
        quantumCircuit: _description_
    """
    qc = QuantumCircuit(name=name)
    for i in range(len(q_var_reg)):
        qc.add_register(q_var_reg[i])
        qc.add_register(c_reg[i])
    for i in range(len(q_anc_reg)):
        qc.add_register(q_anc_reg[i])
    qc.add_register(q_fout)

    ansatz(qc, q_var_reg)
    qc.x(q_fout)
    qc.h(q_fout)

    return qc


def grover_operator(size_q_var, ancillas=None, mode="noancilla"):
    """_summary_

    Args:
        qc (quantumCircuit): _description_
        q_var_reg (quantumRegister): decision variables
    """
    qc = QuantumCircuit(size_q_var, name="Grover Operator")
    q_var_reg = [i for i in range(size_q_var)]

    for i in range(size_q_var):
        qc.h(i)
        qc.x(i)
    qtools.n_cz(
        qc,
        q_var_reg[: size_q_var - 1],
        q_var_reg[size_q_var - 1 : size_q_var],
        ancillas,
        mode,
    )
    for i in range(size_q_var):
        qc.x(i)
        qc.h(i)
    return qc
