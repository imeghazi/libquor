from qiskit import QuantumCircuit


def maj(qc, c, a, b):
    qc.cx(a, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


def uma(qc, c, a, b):
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(c, b)


def un_maj(qc, c, a, b):
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(a, b)


def un_uma(qc, c, a, b):
    qc.cx(c, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


##################################################################################
# Somme : (a, b) -> (a, a + b)


def add(number_of_qubits_per_value):
    qc = QuantumCircuit(number_of_qubits_per_value * 2 + 2, name="Sum")

    qbits = []
    c = [i for i in range(1)]
    qbits = qbits[:] + c[:]

    a = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value)]
    qbits = qbits[:] + a[:]

    b = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value + 1)]
    qbits = qbits[:] + b[:]

    maj(qc, c[0], a[0], b[0])
    for i in range(1, number_of_qubits_per_value, 1):
        maj(qc, a[i - 1], a[i], b[i])
    qc.cx(a[number_of_qubits_per_value - 1], b[number_of_qubits_per_value])
    for i in range(number_of_qubits_per_value - 1, 0, -1):
        uma(qc, a[i - 1], a[i], b[i])
    uma(qc, c[0], a[0], b[0])
    return qc


def un_add(number_of_qubits_per_value):
    qc = QuantumCircuit(number_of_qubits_per_value * 2 + 2, name="InvSum")

    qbits = []
    c = [i for i in range(1)]
    qbits = qbits[:] + c[:]

    a = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value)]
    qbits = qbits[:] + a[:]

    b = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value + 1)]
    qbits = qbits[:] + b[:]

    un_uma(qc, c[0], a[0], b[0])
    for i in range(1, number_of_qubits_per_value, 1):
        un_uma(qc, a[i - 1], a[i], b[i])
    qc.cx(a[number_of_qubits_per_value - 1], b[number_of_qubits_per_value])
    for i in range(number_of_qubits_per_value - 1, 0, -1):
        un_maj(qc, a[i - 1], a[i], b[i])
    un_maj(qc, c[0], a[0], b[0])

    return qc


##################################################################################
# Différence : (a, b) -> (a, b - a)


def subs(qc, c, a, b, n_bit):
    un_uma(qc, c[0], a[0], b[0])
    for i in range(n_bit - 1, 0, -1):
        un_uma(qc, a[i - 1], a[i], b[i])
    qc.cx(a[n_bit - 1], b[n_bit])
    for i in range(1, n_bit, 1):
        un_maj(qc, a[i - 1], a[i], b[i])
    un_maj(qc, c[0], a[0], b[0])


def un_subs(qc, c, a, b, n_bit):
    maj(qc, c[0], a[0], b[0])
    for i in range(1, n_bit, 1):
        maj(qc, a[i - 1], a[i], b[i])
    qc.cx(a[n_bit - 1], b[n_bit])
    for i in range(n_bit - 1, 0, -1):
        uma(qc, a[i - 1], a[i], b[i])
    uma(qc, c[0], a[0], b[0])


# Différence controlée : (a, b) -> (a, b - a) si (a < b) et (a - b) sinon


def positive_subs(qc, c, a, b, control, n_bit):
    leq(qc, c, b, a, control, n_bit)
    integerSwap(qc, control, a, b)
    un_uma(qc, c, a, b, n_bit)
    qc.cx(a[n_bit - 1], b[n_bit])
    un_maj(qc, c, a, b, n_bit)


def un_positive_csubs(qc, c, a, b, control, n_bit):
    maj(qc, c, a, b, n_bit)
    qc.cx(a[n_bit - 1], b[n_bit])
    uma(qc, c, a, b, n_bit)
    integerSwap(qc, control, a, b)
    leq(qc, c, b, a, control, n_bit)


##################################################################################


def cmaj(qc, control, c, a, b, ancillas=None, mode="noancilla"):
    qc.mcx([control, a], b, ancillas, mode)
    qc.mcx([control, a], c, ancillas, mode)
    qc.mcx([control, c, b], a, ancillas, mode)


def cuma(qc, control, c, a, b, ancillas=None, mode="noancilla"):
    qc.mcx([control, c, b], a, ancillas, mode)
    qc.mcx([control, a], c, ancillas, mode)
    qc.mcx([control, c], b, ancillas, mode)


def un_cmaj(qc, control, c, a, b, ancillas=None, mode="noancilla"):
    qc.mcx([control, c, b], a, ancillas, mode)
    qc.mcx([control, a], c, ancillas, mode)
    qc.mcx([control, a], b, ancillas, mode)


def un_cuma(qc, control, c, a, b, ancillas=None, mode="noancilla"):
    qc.mcx([control, c], b, ancillas, mode)
    qc.mcx([control, a], c, ancillas, mode)
    qc.mcx([control, c, b], a, ancillas, mode)


##################################################################################
# Somme controllé : (control, a, b) -> (control, a, a + b) si control = 1, (control, a , b) sinon


def cadd(qc, control, c, a, b, n_bit, ancillas=None, mode="noancilla"):
    cmaj(qc, control, c[0], a[0], b[0], ancillas, mode)
    for i in range(1, n_bit, 1):
        cmaj(qc, control, a[i - 1], a[i], b[i])
    qc.mcx([control, a[n_bit - 1]], b[n_bit], ancillas, mode)
    for i in range(n_bit - 1, 0, -1):
        cuma(qc, control, a[i - 1], a[i], b[i], ancillas, mode)
    cuma(qc, control, c[0], a[0], b[0], ancillas, mode)


def un_cadd(qc, control, c, a, b, n_bit, ancillas=None, mode="noancilla"):
    un_cuma(qc, control, c[0], a[0], b[0], ancillas, mode)
    for i in range(n_bit - 1, 0, -1):
        un_cuma(qc, control, a[i - 1], a[i], b[i], ancillas, mode)
    qc.mcx([control, a[n_bit - 1]], b[n_bit], ancillas, mode)
    for i in range(1, n_bit, 1):
        un_cmaj(qc, control, a[i - 1], a[i], b[i], ancillas, mode)
    un_cmaj(qc, control, c[0], a[0], b[0], ancillas, mode)


##################################################################################
# Différence controllé : (control, a, b) -> (control, a, b - a) si control = 1, (control, a , b) sinon


def csubs(qc, control, c, a, b, n_bit, ancillas=None, mode="noancilla"):
    un_cuma(qc, control, c[0], a[0], b[0], ancillas, mode)
    for i in range(n_bit - 1, 0, -1):
        un_cuma(qc, control, a[i - 1], a, b, n_bit, ancillas, mode)
    qc.mcx([control, a[n_bit - 1]], b[n_bit], ancillas, mode)
    for i in range(1, n_bit, 1):
        un_cmaj(qc, control, a[i - 1], a[0], b[0], ancillas, mode)
    un_cmaj(qc, control, c[0], a[0], b[0], ancillas, mode)


def un_csubs(qc, control, c, a, b, n_bit, ancillas=None, mode="noancilla"):
    cmaj(qc, control, c[0], a[0], b[0], ancillas, mode)
    for i in range(1, n_bit, 1):
        cmaj(qc, control, a[i - 1], a[0], b[0])
    qc.mcx([control, a[n_bit - 1]], b[n_bit], ancillas, mode)
    for i in range(n_bit - 1, 0, -1):
        cuma(qc, control, a[i - 1], a, b, n_bit, ancillas, mode)
    cuma(qc, control, c[0], a[0], b[0], ancillas, mode)


##################################################################################


##################################################################################
# Swap : (a, b) -> (b, a)


def swap(qc, control, a, b):
    qc.ccx(control, a, b)
    qc.ccx(control, b, a)
    qc.ccx(control, a, b)


def integerSwap(qc, control, a, b):
    for i in range(len(a)):
        swap(qc, control, a[i], b[i])


##################################################################################
# Comparateur : (a, b, res) -> (a, b, (a <= b))
def leq(number_of_qubits_per_value):
    qc = QuantumCircuit(number_of_qubits_per_value * 2 + 2, name="Leq")

    qbits = []
    c = [i for i in range(1)]
    qbits = qbits[:] + c[:]

    a = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value)]
    qbits = qbits[:] + a[:]

    b = [i for i in range(len(qbits), len(qbits) + number_of_qubits_per_value)]
    qbits = qbits[:] + b[:]

    res = [len(qbits)]
    qbits = qbits[:] + res[:]

    qc.barrier()
    un_uma(qc, c[0], a[0], b[0])
    for i in range(1, number_of_qubits_per_value):
        qc.barrier()
        un_uma(qc, a[i - 1], a[i], b[i])
    qc.barrier()
    qc.cx(a[number_of_qubits_per_value - 1], res)
    qc.x(res)
    for i in range(number_of_qubits_per_value - 1, 0, -1):
        qc.barrier()
        uma(qc, a[i - 1], a[i], b[i])
    qc.barrier()
    uma(qc, c[0], a[0], b[0])

    return qc


##################################################################################
# Equal : (a, b, res) -> (a, b, (a == b))
def eq(qc, a, b, res, ancillas=None, mode="noancilla"):
    for i in range(len(a)):
        qc.cx(a[i], b[i])
        qc.x(b[i])
    qc.mcx(b, res, ancillas, mode)
    for i in range(len(a)):
        qc.x(b[i])
        qc.cx(a[i], b[i])


# Not equal : (a, b, res) -> (a, b, (a != b))
def neq(qc, a, b, res):
    eq(qc, a, b, res)
    qc.x(res)


########################################################################
# Additionne les bits de a un à un -> résultat dans b
def bit2bitSum(qc, carry, a, b, anc):
    for i in range(len(a)):
        qc.cx(a[i], anc[0])
        add(qc, carry, anc, b, len(anc) - 2)
        qc.cx(a[i], anc[0])


def un_bit2bitSum(qc, carry, a, b, anc):
    for i in range(len(a) - 1, -1, -1):
        qc.cx(a[i], anc[0])
        un_add(qc, carry, anc, b, len(anc) - 2)
        qc.cx(a[i], anc[0])


########################################################################
