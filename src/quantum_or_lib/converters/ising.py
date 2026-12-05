"""
quantum_or_lib/converters/ising.py

QUBO -> Ising conversion and Ising -> Pauli-string Hamiltonians.
"""

def qubo_to_ising(qubo: dict) -> tuple[float, dict, dict]:
    """QUBO (x in {0,1}) to Ising (s in {-1,1})"""
    offset = 0.0
    h, J = {}, {}
    for (u, v), coeff in qubo.items():
        if u > v: u, v = v, u
        if u == v:
            offset += coeff / 2.0
            h[u] = h.get(u, 0.0) - coeff / 2.0
        else:
            offset += coeff / 4.0
            h[u] = h.get(u, 0.0) - coeff / 4.0
            h[v] = h.get(v, 0.0) - coeff / 4.0
            J[(u, v)] = J.get((u, v), 0.0) + coeff / 4.0
    return offset, h, J

def ising_to_pauli_strings(h: dict, J: dict, num_qubits: int) -> list:
    """Ising into list (QAOA)"""
    pauli_terms = []
    for q, coeff in h.items():
        if abs(coeff) > 1e-9:
            pauli = ["I"] * num_qubits
            pauli[q] = "Z"
            pauli_terms.append((coeff, "".join(pauli)))
    for (q1, q2), coeff in J.items():
        if abs(coeff) > 1e-9:
            pauli = ["I"] * num_qubits
            pauli[q1] = "Z"
            pauli[q2] = "Z"
            pauli_terms.append((coeff, "".join(pauli)))
    return pauli_terms