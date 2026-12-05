"""
quantum_or_lib/core/parameter.py

Parameter — symbolic/numeric circuit parameter backed by a small lazy AST.
"""

from __future__ import annotations
from typing import Union


# Private AST nodes  (never instantiated directly by user code)


class _Const:
    """Leaf : concrete float value."""

    __slots__ = ("value",)

    def __init__(self, value: float):
        """Store the value as a float."""
        self.value = float(value)

    def __repr__(self) -> str:
        """The value's repr."""
        return f"{self.value!r}"


class _Symbol:
    """Leaf : named symbolic parameter."""

    __slots__ = ("name",)

    def __init__(self, name: str):
        """
        Args:
            name: non-empty symbol name.

        Raises:
            TypeError: if name is not a non-empty string.
        """
        if not isinstance(name, str) or not name:
            raise TypeError("Symbol name must be a non-empty string.")
        self.name = name

    def __repr__(self) -> str:
        """The symbol name."""
        return self.name


class _Node:
    """
    Internal binary or unary AST node.

    op       : 'add' | 'sub' | 'mul' | 'div' | 'neg'
    left     : Parameter (always present)
    right    : Parameter (None for unary 'neg')
    """

    __slots__ = ("op", "left", "right")
    UNARY = frozenset({"neg"})
    BINARY = frozenset({"add", "sub", "mul", "div"})

    def __init__(self, op: str, left: "Parameter", right: "Parameter | None" = None):
        """
        Args:
            op:    one of 'add', 'sub', 'mul', 'div', 'neg'.
            left:  left operand.
            right: right operand (None for 'neg').

        Raises:
            ValueError: on an unknown op or a binary op without right operand.
        """
        if op not in self.UNARY | self.BINARY:
            raise ValueError(f"Unknown op {op!r}")
        if op in self.BINARY and right is None:
            raise ValueError(f"Binary op {op!r} requires a right operand.")
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        """Infix representation, fully parenthesised."""
        if self.op == "neg":
            return f"(-{self.left!r})"
        symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        return f"({self.left!r} {symbols[self.op]} {self.right!r})"


_ASTNode = Union[_Const, _Symbol, _Node]


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class Parameter:
    """
    Symbolic or numeric quantum circuit parameter with full arithmetic support.

    Construction
    ------------
    Parameter(0.5)          # concrete float
    Parameter("theta_0")    # symbolic atom
    Parameter(other)        # copy / coerce from another Parameter

    Arithmetic
    ----------
    All standard operators (+, -, *, /, unary -) are supported between any
    combination of Parameters and plain int/float values.  The result is always
    a new Parameter holding a lazy AST - no evaluation happens until the
    parameter is resolved via bind() or _resolve_numeric_param().

    Examples
    --------
    >>> a = Parameter("alpha")
    >>> b = Parameter("beta")
    >>> expr = a / 2 + b * 3       # Parameter((alpha / 2.0) + (beta * 3.0))
    >>> expr.symbols()             # {'alpha', 'beta'}
    >>> expr.bind({"alpha": 1.0, "beta": 0.5})   # Parameter(2.0)
    >>> float(expr.bind({"alpha": 1.0, "beta": 0.5}))   # 2.0
    """

    def __init__(self, v: Union[float, int, str, "Parameter"]):
        """
        Args:
            v: float/int (constant), str (symbol), Parameter (shared node) or an
               internal AST node.

        Raises:
            TypeError: for bool or any unsupported type.
        """
        if isinstance(v, Parameter):
            self._node: _ASTNode = v._node
        elif isinstance(v, bool):
            raise TypeError("bool is not a valid Parameter value.")
        elif isinstance(v, (int, float)):
            self._node = _Const(float(v))
        elif isinstance(v, str):
            self._node = _Symbol(v)
        elif isinstance(v, (_Const, _Symbol, _Node)):
            self._node = v
        else:
            raise TypeError(
                f"Parameter() expects float, int, str, or Parameter — got {type(v).__name__}."
            )

    @staticmethod
    def _wrap(node: _ASTNode) -> "Parameter":
        """Build a Parameter around an existing AST node without validation."""
        p = object.__new__(Parameter)
        p._node = node
        return p

    @staticmethod
    def _coerce(other) -> "Parameter":
        """Return other as a Parameter (wrapping plain numbers/strings)."""
        if isinstance(other, Parameter):
            return other
        return Parameter(other)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def is_concrete(self) -> bool:
        """True iff the parameter contains no unbound symbols."""
        return isinstance(self._node, _Const)

    def symbols(self) -> set[str]:
        """Return the set of all unbound symbolic names in this expression."""
        return _collect_symbols(self._node)

    # ------------------------------------------------------------------
    # Binding
    # ------------------------------------------------------------------

    def bind(self, values: dict[str, float]) -> "Parameter":
        """
        Return a new Parameter with the given symbols substituted.
        Symbols not present in `values` remain symbolic.
        If all symbols are bound the result is a concrete Parameter.
        Performs constant-folding automatically.
        """
        new_node = _bind_node(self._node, values)
        return Parameter._wrap(new_node)

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other) -> "Parameter":
        """self + other, as a lazy expression."""
        return Parameter._wrap(_Node("add", self, self._coerce(other)))

    def __radd__(self, other) -> "Parameter":
        """other + self, as a lazy expression."""
        return Parameter._wrap(_Node("add", self._coerce(other), self))

    def __sub__(self, other) -> "Parameter":
        """self - other, as a lazy expression."""
        return Parameter._wrap(_Node("sub", self, self._coerce(other)))

    def __rsub__(self, other) -> "Parameter":
        """other - self, as a lazy expression."""
        return Parameter._wrap(_Node("sub", self._coerce(other), self))

    def __mul__(self, other) -> "Parameter":
        """self * other, as a lazy expression."""
        return Parameter._wrap(_Node("mul", self, self._coerce(other)))

    def __rmul__(self, other) -> "Parameter":
        """other * self, as a lazy expression."""
        return Parameter._wrap(_Node("mul", self._coerce(other), self))

    def __truediv__(self, other) -> "Parameter":
        """
        self / other, as a lazy expression.

        Raises:
            ZeroDivisionError: if other is a concrete zero.
        """
        o = self._coerce(other)
        if o.is_concrete() and _evaluate(o._node, {}) == 0.0:
            raise ZeroDivisionError("Parameter division by zero.")
        return Parameter._wrap(_Node("div", self, o))

    def __rtruediv__(self, other) -> "Parameter":
        """
        other / self, as a lazy expression.

        Raises:
            ZeroDivisionError: if self is a concrete zero.
        """
        if self.is_concrete() and _evaluate(self._node, {}) == 0.0:
            raise ZeroDivisionError("Parameter division by zero.")
        return Parameter._wrap(_Node("div", self._coerce(other), self))

    def __neg__(self) -> "Parameter":
        """-self, as a lazy expression."""
        return Parameter._wrap(_Node("neg", self))

    def __pos__(self) -> "Parameter":
        """+self (same expression)."""
        return Parameter._wrap(self._node)

    def __abs__(self) -> "Parameter":
        """
        abs(self) for concrete parameters.

        Raises:
            TypeError: if the parameter is symbolic.
        """
        if self.is_concrete():
            return Parameter(abs(_evaluate(self._node, {})))
        raise TypeError("abs() is not supported on symbolic Parameters.")

    # Conversion

    def __float__(self) -> float:
        """
        Numeric value of a concrete parameter.

        Raises:
            TypeError: if any symbol is still unbound.
        """
        if not self.is_concrete():
            raise TypeError(
                f"Cannot convert symbolic Parameter {self!r} to float. "
                "Bind all symbols first."
            )
        return _evaluate(self._node, {})

    def __int__(self) -> int:
        """int(float(self))."""
        return int(float(self))

    # Comparison / hashing

    def __eq__(self, other) -> bool:
        """Structural equality with a Parameter, numeric equality with an int/float."""
        if isinstance(other, Parameter):
            return _structurally_equal(self._node, other._node)
        if isinstance(other, (int, float)):
            return self.is_concrete() and _evaluate(self._node, {}) == float(other)
        return NotImplemented

    def __hash__(self) -> int:
        """Hash of the expression structure (consistent with __eq__ between Parameters)."""
        return hash(_hash_node(self._node))

    def __repr__(self) -> str:
        """Parameter(<expression>)."""
        return f"Parameter({self._node!r})"


# AST traversal helpers


def _collect_symbols(node: _ASTNode) -> set[str]:
    """Set of symbol names appearing in the AST."""
    if isinstance(node, _Const):
        return set()
    if isinstance(node, _Symbol):
        return {node.name}
    syms = _collect_symbols(node.left._node)
    if node.right is not None:
        syms |= _collect_symbols(node.right._node)
    return syms


def _evaluate(node: _ASTNode, values: dict[str, float]) -> float:
    """Recursively evaluate the AST with the given bindings."""
    if isinstance(node, _Const):
        return node.value
    if isinstance(node, _Symbol):
        if node.name not in values:
            raise KeyError(
                f"Unbound symbol '{node.name}'. Pass its value in the binding dict."
            )
        return float(values[node.name])
    left_val = _evaluate(node.left._node, values)
    if node.op == "neg":
        return -left_val
    right_val = _evaluate(node.right._node, values)
    if node.op == "add":
        return left_val + right_val
    if node.op == "sub":
        return left_val - right_val
    if node.op == "mul":
        return left_val * right_val
    if node.op == "div":
        if right_val == 0.0:
            raise ZeroDivisionError("Division by zero during Parameter evaluation.")
        return left_val / right_val
    raise ValueError(f"Unknown op {node.op!r}")  # unreachable


def _bind_node(node: _ASTNode, values: dict[str, float]) -> _ASTNode:
    """Substitute symbols and constant-fold where possible."""
    if isinstance(node, _Const):
        return node
    if isinstance(node, _Symbol):
        return _Const(float(values[node.name])) if node.name in values else node
    new_left = Parameter._wrap(_bind_node(node.left._node, values))
    new_right = (
        Parameter._wrap(_bind_node(node.right._node, values))
        if node.right is not None
        else None
    )
    new_node = _Node(node.op, new_left, new_right)
    # constant-fold: collapse fully concrete nodes immediately
    if new_left.is_concrete() and (new_right is None or new_right.is_concrete()):
        return _Const(_evaluate(new_node, {}))
    return new_node


def _structurally_equal(a: _ASTNode, b: _ASTNode) -> bool:
    """True if two ASTs have the same shape, ops, constants and symbol names."""
    if type(a) is not type(b):
        return False
    if isinstance(a, _Const):
        return a.value == b.value
    if isinstance(a, _Symbol):
        return a.name == b.name
    if a.op != b.op:
        return False
    if not _structurally_equal(a.left._node, b.left._node):
        return False
    if a.right is None:
        return b.right is None
    if b.right is None:
        return False
    return _structurally_equal(a.right._node, b.right._node)


def _hash_node(node: _ASTNode) -> tuple:
    """Hashable tuple encoding of the AST structure."""
    if isinstance(node, _Const):
        return ("const", node.value)
    if isinstance(node, _Symbol):
        return ("sym", node.name)
    rh = _hash_node(node.right._node) if node.right else None
    return (node.op, _hash_node(node.left._node), rh)
