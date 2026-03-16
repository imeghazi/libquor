import mylib.libquantumarithmoperations as qarithmlib
from qiskit import QuantumCircuit


def all_diff(
    number_of_var,
    size_var_register,
    name="AllDiff",
    ancillas=None,
    mode="noancilla",
):
    """Create a circuit that implements an all different constraint between register of the var_register

    Args:
        number_of_var (_type_): _description_
        size_var_register (_type_): _description_
        name (str, optional): _description_. Defaults to "AllDiff".
        ancillas (_type_, optional): _description_. Defaults to None.
        mode (str, optional): _description_. Defaults to "noancilla".

    Returns:
        _type_: _description_
    """

    qbits = [
        i
        for i in range(
            (number_of_var * size_var_register)
            + int(((number_of_var * (number_of_var - 1)) / 2))
            + 1
        )
    ]
    qc = QuantumCircuit(len(qbits), name=name)

    k = 0
    for i in range(number_of_var):
        for j in range(i + 1, number_of_var):
            qarithmlib.neq(
                qc,
                qbits[
                    i * size_var_register : i * size_var_register + size_var_register
                ],
                qbits[
                    j * size_var_register : j * (size_var_register) + size_var_register
                ],
                qbits[(number_of_var * size_var_register) + k],
            )
            qc.barrier()
            k = k + 1
    qc.mcx(
        qbits[
            number_of_var * size_var_register : number_of_var * size_var_register
            + int((number_of_var * (number_of_var - 1)) / 2)
        ],
        qbits[len(qbits) - 1],
        ancillas,
        mode,
    )

    return qc


def un_all_diff(
    number_of_var,
    size_var_register,
    name="AllDiff",
    ancillas=None,
    mode="noancilla",
):
    """Create a circuit that implements an all different constraint between register of the var_register

    Args:
        number_of_var (_type_): _description_
        size_var_register (_type_): _description_
        name (str, optional): _description_. Defaults to "AllDiff".
        ancillas (_type_, optional): _description_. Defaults to None.
        mode (str, optional): _description_. Defaults to "noancilla".

    Returns:
        _type_: _description_
    """

    qbits = [
        i
        for i in range(
            (number_of_var * size_var_register)
            + int(((number_of_var * (number_of_var - 1)) / 2))
            + 1
        )
    ]
    qc = QuantumCircuit(len(qbits), name=name)

    qc.mcx(
        qbits[
            number_of_var * size_var_register : number_of_var * size_var_register
            + int((number_of_var * (number_of_var - 1)) / 2)
        ],
        qbits[len(qbits) - 1],
        ancillas,
        mode,
    )
    k = 0
    for i in range(number_of_var):
        for j in range(i + 1, number_of_var):
            qarithmlib.neq(
                qc,
                qbits[
                    i * size_var_register : i * size_var_register + size_var_register
                ],
                qbits[
                    j * size_var_register : j * (size_var_register) + size_var_register
                ],
                qbits[(number_of_var * size_var_register) + k],
            )
            qc.barrier()
            k = k + 1

    return qc
