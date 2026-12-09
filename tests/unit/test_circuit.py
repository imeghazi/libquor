import numpy as np
import pytest

from quantum_or_lib.core.circuit import BoxInstruction, QCircuit
from quantum_or_lib.core.parameter import Parameter
from support.reference import statevector


def test_registers_allocate_flat_indices():
    qc = QCircuit(name="r")
    q = qc.add_register("q", 3)
    anc = qc.add_register("anc", 2)
    c = qc.add_register("c", 3, kind="classical")
    assert list(q) == [0, 1, 2]
    assert list(anc) == [3, 4]
    assert list(c) == [0, 1, 2]
    assert (qc.num_qubits, qc.num_clbits) == (5, 3)
    assert [r.name for r in qc.registers] == ["q", "anc", "c"]


def test_gate_angles_accept_names_tuples_and_parameters():
    qc = QCircuit(1)
    qc.rx("a", 0)
    qc.ry(("b", 2.0), 0)
    qc.rz(Parameter("c") + 1, 0)
    qc.p(0.5, 0)
    assert qc.parameters() == {"a", "b", "c"}
    assert not qc.is_concrete()
    bound = qc.bind({"a": 0.1, "b": 0.2, "c": 0.3})
    assert bound.is_concrete()
    assert qc.parameters() == {"a", "b", "c"}  # bind does not mutate
    ys = [i.params[0] for i in bound.instructions]
    assert ys[0] == pytest.approx(0.1) and ys[1] == pytest.approx(0.4)
    assert ys[2] == pytest.approx(1.3)


def test_measure_bounds_and_clbits():
    qc = QCircuit(2)
    with pytest.raises(ValueError):
        qc.measure(0, 0)  # no clbits yet
    qc.ensure_clbits(2)
    qc.ensure_clbits(1)  # never shrinks
    assert qc.num_clbits == 2
    with pytest.raises(ValueError):
        qc.measure(2, 0)
    qc.measure_all()
    assert [(i.qubits, i.clbits) for i in qc.instructions] == [((0,), (0,)), ((1,), (1,))]
    with pytest.raises(ValueError):
        qc.measure_all(qubits=[0, 1], clbits=[0])


def test_append_boxes_and_flatten_remaps():
    sub = QCircuit(2, name="Bell")
    sub.h(0)
    sub.cx(0, 1)
    qc = QCircuit(3)
    qc.append(sub, [2, 0])
    assert isinstance(qc.instructions[0], BoxInstruction)
    assert len(qc) == 1
    flat = qc.flatten()
    assert [(i.gate, i.qubits) for i in flat.instructions] == [("h", (2,)), ("cx", (2, 0))]
    with pytest.raises(ValueError):
        qc.append(sub, [0])


def test_nested_boxes_flatten_and_parameters():
    inner = QCircuit(1, name="inner")
    inner.rx("t", 0)
    mid = QCircuit(2, name="mid")
    mid.append(inner, [1])
    top = QCircuit(3)
    top.append(mid, [2, 0])
    assert top.parameters() == {"t"}
    flat = top.flatten()
    assert [(i.gate, i.qubits) for i in flat.instructions] == [("rx", (0,))]
    bound = top.bind({"t": 0.7})
    assert bound.is_concrete()


def test_flatten_equivalent_state():
    sub = QCircuit(2)
    sub.ry(0.3, 0)
    sub.cx(0, 1)
    qc = QCircuit(3)
    qc.h(1)
    qc.append(sub, [1, 2])
    direct = QCircuit(3)
    direct.h(1)
    direct.ry(0.3, 1)
    direct.cx(1, 2)
    assert np.allclose(statevector(qc), statevector(direct))


def test_depth():
    qc = QCircuit(3)
    assert qc.depth() == 0
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    qc.x(2)
    assert qc.depth() == 2
    sub = QCircuit(2)
    sub.h(0)
    sub.cx(0, 1)
    qc.append(sub, [1, 2])
    assert qc.depth() == 4


def test_mcx_records_controls_target_ancillas():
    qc = QCircuit(6)
    qc.mcx([0, 1, 2], 3, ancillas=[4])
    (inst,) = qc.instructions
    assert inst.gate == "mcx"
    assert inst.qubits == (0, 1, 2, 3, 4)
    assert float(inst.params[0]) == 3


def test_mcx_ancillas_are_optional_and_distinct():
    qc = QCircuit(6)
    qc.mcx([0, 1, 2, 3, 4], 5)  # no ancilla needed
    assert qc.instructions[0].qubits == (0, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        qc.mcx([0, 1], 1)
    with pytest.raises(ValueError):
        qc.mcx([0, 1], 2, ancillas=[0])


def test_inverse_reverses_and_negates_rotations():
    from support.reference import classical_run

    qc = QCircuit(3, name="u")
    qc.x(0)
    qc.cx(0, 1)
    qc.rz("g", 2)
    qc.mcx([0, 1], 2)
    inv = qc.inverse()
    assert inv.name == "u_dg"
    gates = [i.gate for i in inv.instructions]
    assert gates == ["mcx", "rz", "cx", "x"]
    assert inv.bind({"g": 0.5}).instructions[1].params[0] == -0.5

    rev = QCircuit(3)
    rev.x(0)
    rev.cx(0, 1)
    rev.ccx(0, 1, 2)
    both = QCircuit(3)
    both.append(rev, [0, 1, 2])
    both.append(rev.inverse(), [0, 1, 2])
    for bits in ([0, 0, 0], [1, 0, 1], [1, 1, 0]):
        assert classical_run(both, bits) == bits


def test_inverse_rejects_measurements():
    qc = QCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(ValueError):
        qc.inverse()


def test_repr_mentions_free_parameters():
    qc = QCircuit(1, name="x")
    qc.rz("g", 0)
    assert "g" in repr(qc)
