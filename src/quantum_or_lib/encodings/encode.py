import mylib.libclassic as clib
from qiskit import QuantumCircuit, QuantumRegister


def encode(qc, v, q):
    v_b = clib.bitfield(v)
    v_b.reverse()
    n = len(q)
    clib.complement(v_b, n)
    for b in range(n):
        if v_b[b] == 1:
            qc.x(q[b])


def control_encode(qc, control, v, q):
    v_b = clib.bitfield(v)
    v_b.reverse()
    n = len(q)
    clib.complement(v_b, n)
    for b in range(n):
        if v_b[b] == 1:
            qc.cx(control, q[b])


def encodeInv(qc, v, q):
    v_b = clib.bitfield(v)
    v_b.reverse()
    n = len(q)
    clib.complement(v_b, n)
    for b in range(n):
        if v_b[b] == 0:
            qc.x(q[b])


def entangle(
    qc, value, index_register, value_register, ancillas=None, mode="noancilla"
):
    v_b = clib.bitfield(value)
    n = len(value_register)
    v_b.reverse()
    clib.complement(v_b, n)
    for i in range(n):
        if v_b[i] == 1:
            qc.mcx(index_register, value_register[i], ancillas, mode)


def encode_vector(
    vector: list,
    number_of_qubits_per_index: int,
    number_of_qubits_per_value,
    name="VectorEnc",
):
    qbits = [i for i in range(number_of_qubits_per_index + number_of_qubits_per_value)]
    circuit = QuantumCircuit(len(qbits), name=name)
    index = qbits[:number_of_qubits_per_index]

    for i in range(len(vector)):
        encodeInv(circuit, i, index)
        entangle(
            circuit,
            vector[i],
            index,
            qbits[number_of_qubits_per_index : len(qbits)],
        )
        encodeInv(circuit, i, index)
    return circuit


def encode_2D_matrix(
    matrix: list,
    number_of_qubits_per_index: int,
    number_of_qubits_per_value: int,
    name="MatrixEnc",
    ancillas: QuantumRegister = None,
    mode: str = "noancilla",
):
    """
    Entangle all 2D matrix values between indexes register index_register[0], index_register[1] and value register

    Args:
        qc (QuantumCircuit): _description_
        matrix (list): _description_
        index_registers (list): list of 2 indexes register
        value_register (QuantumRegister): _description_
        ancillas (QuantumRegister): _description_
        mode (str): _description_
    """
    qbits = [
        i for i in range(number_of_qubits_per_index * 2 + number_of_qubits_per_value)
    ]

    circuit = QuantumCircuit(len(qbits), name=name)

    index = qbits[: number_of_qubits_per_index * 2]
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            encodeInv(circuit, i, qbits[:number_of_qubits_per_index])
            encodeInv(
                circuit,
                j,
                qbits[number_of_qubits_per_index : number_of_qubits_per_index * 2],
            )
            entangle(
                circuit,
                matrix[i][j],
                index,
                qbits[
                    number_of_qubits_per_index * 2 : number_of_qubits_per_index * 2
                    + number_of_qubits_per_value
                ],
                ancillas,
                mode,
            )
            encodeInv(circuit, i, qbits[:number_of_qubits_per_index])
            encodeInv(
                circuit,
                j,
                qbits[number_of_qubits_per_index : number_of_qubits_per_index * 2],
            )
    return circuit
