"""
quantum_or_lib/constraints/alldiff.py

All-different constraint oracle.

Marks the output qubit |1⟩ if and only if all variables in the register
hold pairwise distinct values.

Circuit structure:
    1. For each pair (i, j): apply neq(var_i, var_j) → neq_ancilla[k]
    2. AND all neq results into the output qubit via MCX
    un_all_diff reverses this in the opposite order to uncompute ancillas.

Qubit layout:
    variables  : n_var * size_var qubits (flat, var i at [i*s : (i+1)*s])
    neq_ancilla: n_var*(n_var-1)/2 qubits (one per pair)
    output     : 1 qubit (flipped iff all variables differ)

Public API:
    all_diff(n_var, size_var, backend, ancillas, name)     standalone QCircuit
    un_all_diff(n_var, size_var, backend, ancillas, name)  standalone inverse QCircuit
    apply_all_diff(qc, var_qubits, n_var, size_var, neq_ancillas, mcx_ancillas, out)
    apply_un_all_diff(qc, var_qubits, n_var, size_var, neq_ancillas, mcx_ancillas, out)
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.arithmetic.comparators import apply_neq
from quantum_or_lib.arithmetic._validation import (
    check_positive,
    check_ancillas_for_mcx,
)


# ---------------------------------------------------------------------------
# Internal layout helper
# ---------------------------------------------------------------------------


def _layout(n_var: int, size_var: int) -> tuple:
    """
    Builds qubit index lists for a standalone all_diff circuit.

    Args:
        n_var:    number of variables.
        size_var: number of qubits per variable.

    Returns:
        Tuple (var_qubits, neq_ancillas, output) where:
            var_qubits:   flat list of all variable qubit indices.
            neq_ancillas: one ancilla per pair, n_var*(n_var-1)/2 qubits.
            output:       index of the single output qubit.
    """
    n_pairs = n_var * (n_var - 1) // 2
    var_qubits = list(range(n_var * size_var))
    neq_ancillas = list(range(n_var * size_var, n_var * size_var + n_pairs))
    output = n_var * size_var + n_pairs
    return var_qubits, neq_ancillas, output


# ---------------------------------------------------------------------------
# In-place operations
# ---------------------------------------------------------------------------


def apply_all_diff(
    qc: QCircuit,
    var_qubits: list,
    n_var: int,
    size_var: int,
    neq_ancillas: list,
    mcx_ancillas: list,
    output,
):
    """
    Applies the all-different constraint oracle in place.

    Computes: output |= AND(neq(var_i, var_j) for all i < j)

    Args:
        qc:           QCircuit to append gates to.
        var_qubits:   flat list of all variable qubits.
                      Variable i occupies var_qubits[i*size_var:(i+1)*size_var].
        n_var:        number of variables.
        size_var:     number of qubits per variable.
        neq_ancillas: ancilla qubits to store pairwise neq results.
                      Must contain at least n_var*(n_var-1)/2 qubits.
        mcx_ancillas: ancilla qubits for the final MCX decomposition.
        output:       output qubit, flipped iff all variables are distinct.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if n_var < 2.
        ValueError: if size_var <= 0.
        ValueError: if neq_ancillas has fewer than n_var*(n_var-1)/2 qubits.
        ValueError: if not enough mcx_ancillas for the final MCX.
    """
    if n_var < 2:
        raise ValueError(f"all_diff requires at least 2 variables, got {n_var}.")
    check_positive(size_var, "size_var")

    n_pairs = n_var * (n_var - 1) // 2
    if len(neq_ancillas) < n_pairs:
        raise ValueError(
            f"all_diff needs at least {n_pairs} neq ancilla qubits "
            f"for {n_var} variables, got {len(neq_ancillas)}."
        )
    check_ancillas_for_mcx(neq_ancillas[:n_pairs], mcx_ancillas, "mcx_ancillas")

    # Phase 1: compute pairwise neq into ancillas
    k = 0
    for i in range(n_var):
        for j in range(i + 1, n_var):
            a = var_qubits[i * size_var : (i + 1) * size_var]
            b = var_qubits[j * size_var : (j + 1) * size_var]
            apply_neq(qc, a, b, neq_ancillas[k], mcx_ancillas)
            qc.barrier()
            k += 1

    # Phase 2: AND all neq results into output qubit
    qc.mcx(neq_ancillas[:n_pairs], output, mcx_ancillas)


def apply_un_all_diff(
    qc: QCircuit,
    var_qubits: list,
    n_var: int,
    size_var: int,
    neq_ancillas: list,
    mcx_ancillas: list,
    output,
):
    """
    Inverse of apply_all_diff. Uncomputes all ancilla qubits.
    Must be called with identical arguments as apply_all_diff.

    Args:
        qc:           QCircuit to append gates to.
        var_qubits:   flat list of all variable qubits.
        n_var:        number of variables.
        size_var:     number of qubits per variable.
        neq_ancillas: ancilla qubits holding the pairwise neq results.
        mcx_ancillas: ancilla qubits for MCX decomposition.
        output:       output qubit to uncompute.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if n_var < 2.
        ValueError: if size_var <= 0.
        ValueError: if neq_ancillas has fewer than n_var*(n_var-1)/2 qubits.
        ValueError: if not enough mcx_ancillas for the final MCX.
    """
    if n_var < 2:
        raise ValueError(f"un_all_diff requires at least 2 variables, got {n_var}.")
    check_positive(size_var, "size_var")

    n_pairs = n_var * (n_var - 1) // 2
    if len(neq_ancillas) < n_pairs:
        raise ValueError(
            f"un_all_diff needs at least {n_pairs} neq ancilla qubits "
            f"for {n_var} variables, got {len(neq_ancillas)}."
        )
    check_ancillas_for_mcx(neq_ancillas[:n_pairs], mcx_ancillas, "mcx_ancillas")

    # Phase 1: uncompute AND (MCX is self-inverse)
    qc.mcx(neq_ancillas[:n_pairs], output, mcx_ancillas)

    # Phase 2: uncompute pairwise neq in reverse order
    k = n_pairs - 1
    for i in range(n_var - 1, -1, -1):
        for j in range(n_var - 1, i, -1):
            a = var_qubits[i * size_var : (i + 1) * size_var]
            b = var_qubits[j * size_var : (j + 1) * size_var]
            apply_neq(qc, a, b, neq_ancillas[k], mcx_ancillas)
            qc.barrier()
            k -= 1


# ---------------------------------------------------------------------------
# Standalone subcircuit factories
# ---------------------------------------------------------------------------


def all_diff(
    n_var: int,
    size_var: int,
    backend: str = "pytket",
    mcx_ancillas: list = None,
    name: str = "AllDiff",
) -> QCircuit:
    """
    Returns a standalone all-different constraint oracle circuit.

    Qubit layout: [variables(n_var*size_var), neq_ancillas(n_pairs), output(1)]
    Total: n_var*size_var + n_var*(n_var-1)/2 + 1 qubits

    Args:
        n_var:        number of variables.
        size_var:     number of qubits per variable.
        backend:      target backend, 'pytket' (default) or 'qiskit'.
        mcx_ancillas: external ancilla qubits for MCX decomposition.
        name:         circuit name.

    Returns:
        QCircuit implementing the all-different oracle.

    Raises:
        ValueError: if n_var < 2.
        ValueError: if size_var <= 0.
    """
    if n_var < 2:
        raise ValueError(f"all_diff requires at least 2 variables, got {n_var}.")
    check_positive(size_var, "size_var")

    n_pairs = n_var * (n_var - 1) // 2
    n_total = n_var * size_var + n_pairs + 1
    qc = QCircuit(n_total, backend=backend, name=name)
    var_qubits, neq_ancillas, output = _layout(n_var, size_var)
    apply_all_diff(qc, var_qubits, n_var, size_var, neq_ancillas, mcx_ancillas, output)
    return qc


def un_all_diff(
    n_var: int,
    size_var: int,
    backend: str = "pytket",
    mcx_ancillas: list = None,
    name: str = "InvAllDiff",
) -> QCircuit:
    """
    Returns a standalone inverse all-different constraint circuit.

    Same qubit layout as all_diff().

    Args:
        n_var:        number of variables.
        size_var:     number of qubits per variable.
        backend:      target backend, 'pytket' (default) or 'qiskit'.
        mcx_ancillas: external ancilla qubits for MCX decomposition.
        name:         circuit name.

    Returns:
        QCircuit implementing the inverse all-different oracle.

    Raises:
        ValueError: if n_var < 2.
        ValueError: if size_var <= 0.
    """
    if n_var < 2:
        raise ValueError(f"un_all_diff requires at least 2 variables, got {n_var}.")
    check_positive(size_var, "size_var")

    n_pairs = n_var * (n_var - 1) // 2
    n_total = n_var * size_var + n_pairs + 1
    qc = QCircuit(n_total, backend=backend, name=name)
    var_qubits, neq_ancillas, output = _layout(n_var, size_var)
    apply_un_all_diff(
        qc, var_qubits, n_var, size_var, neq_ancillas, mcx_ancillas, output
    )
    return qc
