import math

import pytest

from quantum_or_lib.core.parameter import Parameter


def test_concrete_and_symbolic():
    assert Parameter(1.5).is_concrete()
    assert float(Parameter(2)) == 2.0
    t = Parameter("theta")
    assert not t.is_concrete()
    assert t.symbols() == {"theta"}


@pytest.mark.parametrize(
    "build, expected",
    [
        (lambda a, b: a + b, 5.0),
        (lambda a, b: a - b, -1.0),
        (lambda a, b: a * b, 6.0),
        (lambda a, b: a / b, 2 / 3),
        (lambda a, b: -a + 2 * b - 1, 3.0),
        (lambda a, b: 3 - a, 1.0),
        (lambda a, b: 6 / b, 2.0),
        (lambda a, b: +a, 2.0),
    ],
)
def test_arithmetic_binds(build, expected):
    expr = build(Parameter("a"), Parameter("b"))
    assert expr.symbols() <= {"a", "b"}
    assert math.isclose(float(expr.bind({"a": 2, "b": 3})), expected)


def test_partial_bind_keeps_free_symbols():
    expr = Parameter("a") * Parameter("b")
    partial = expr.bind({"a": 2.0})
    assert not partial.is_concrete()
    assert partial.symbols() == {"b"}
    assert float(partial.bind({"b": 4.0})) == 8.0


def test_float_of_symbolic_raises():
    with pytest.raises(TypeError):
        float(Parameter("x"))


def test_abs():
    assert float(abs(Parameter(-2.0))) == 2.0
    with pytest.raises(TypeError):
        abs(Parameter("x"))


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        Parameter("x") / 0
    with pytest.raises(ZeroDivisionError):
        1 / Parameter(0.0)


def test_invalid_values():
    with pytest.raises(TypeError):
        Parameter(True)
    with pytest.raises(TypeError):
        Parameter("")


def test_equality_and_hash():
    a1 = Parameter("a") * 2
    a2 = Parameter("a") * 2
    assert a1 == a2
    assert hash(a1) == hash(a2)
    assert Parameter(3.0) == 3.0
    assert Parameter("a") != Parameter("b")
    assert len({a1, a2}) == 1

