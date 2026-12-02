"""Tracing of cost functions written with NumPy.

``minimize`` calls a cost function once, on an ``Expression`` standing for
the point. The operations applied to it are recorded into a graph of the
automatic differentiation engine, which compiles it and evaluates and
differentiates it in Rust at every iteration, without calling back into
Python: constants, and the values computed from them alone, are computed
once.

The engine names its operations as NumPy names its universal functions:
the ufuncs of one or two arguments are recorded by their names, and those
the engine does not have raise a ``TypeError``. Shapes are checked by the
engine as operations are recorded.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Collection, Iterator
from typing import Any, NoReturn, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from riemannopt import _native


class _Graph:
    """The graph of a cost function being traced."""

    def __init__(self) -> None:
        self.native = _native.Graph()
        # The constants recorded, by the identity of the value they come
        # from; the value is kept alive so that its identity stays unique.
        self._constants: dict[int, tuple[object, Expression]] = {}

    def input(self, shape: tuple[int, ...]) -> Expression:
        return Expression(self, self.native.input(list(shape)))

    def lift(self, value: _Operand) -> Expression:
        """`value` as an expression of this graph: constants are recorded."""
        if isinstance(value, Expression):
            if value._graph is not self:
                raise ValueError("the expression comes from the tracing of another cost function")
            return value
        cached = self._constants.get(id(value))
        if cached is not None:
            return cached[1]
        expression = Expression(self, self.native.constant(np.asarray(value, dtype=np.float64)))
        self._constants[id(value)] = (value, expression)
        return expression

    def apply(self, name: str, *operands: _Operand) -> Expression:
        """The operation `name` of the engine applied to `operands`."""
        nodes = [self.lift(operand)._node for operand in operands]
        return Expression(self, self.native.apply(name, *nodes))


class Expression:
    """A value of a cost function being traced: the point, or a value computed from it.

    ``minimize`` calls a cost function written in Python once, on an
    expression standing for the point, and records the operations applied
    to it; NumPy arrays and numbers are constants. Expressions support:

    - the operators ``+``, ``-``, ``*``, ``/`` and ``**``, entry-wise
      between arrays of the same shape or with a scalar, and ``@``;
    - the NumPy functions ``negative``, ``absolute``, ``square``, ``sqrt``,
      ``exp``, ``expm1``, ``log``, ``log1p``, ``sin``, ``cos``, ``tanh``,
      ``add``, ``subtract``, ``multiply``, ``divide``, ``power``,
      ``maximum``, ``minimum`` and ``logaddexp``, entry-wise; ``matmul``,
      ``dot``, ``vdot``, ``outer``, ``trace``, ``transpose`` and
      ``linalg.norm``; ``sum`` and ``mean``, of all the entries or along an
      axis of a matrix;
    - the attributes ``T``, ``shape`` and ``ndim`` and the methods ``sum``,
      ``mean``, ``dot``, ``trace`` and ``transpose``;
    - indexing by integers: ``x[i]``, ``X[i, j]``, the rows ``X[i]`` and the
      columns ``X[:, j]``.

    The value of an expression is unknown while tracing: the cost function
    cannot branch on it.
    """

    __slots__ = ("_graph", "_node", "shape")
    __module__ = "riemannopt"

    shape: tuple[int, ...]
    """The shape of the value, as a NumPy shape."""

    def __init__(self, graph: _Graph, node: _native.Node) -> None:
        self._graph = graph
        self._node = node
        self.shape = node.shape

    @property
    def ndim(self) -> int:
        """The number of dimensions of the value."""
        return len(self.shape)

    @property
    def T(self) -> Expression:
        """The transpose."""
        return _transpose(self)

    def __repr__(self) -> str:
        return f"Expression(shape={self.shape})"

    # ── Arithmetic ──────────────────────────────────────────────────

    def __add__(self, other: _Operand) -> Expression:
        return self._graph.apply("add", self, other)

    def __radd__(self, other: _Operand) -> Expression:
        return self._graph.apply("add", other, self)

    def __sub__(self, other: _Operand) -> Expression:
        return self._graph.apply("subtract", self, other)

    def __rsub__(self, other: _Operand) -> Expression:
        return self._graph.apply("subtract", other, self)

    def __mul__(self, other: _Operand) -> Expression:
        return self._graph.apply("multiply", self, other)

    def __rmul__(self, other: _Operand) -> Expression:
        return self._graph.apply("multiply", other, self)

    def __truediv__(self, other: _Operand) -> Expression:
        return self._graph.apply("divide", self, other)

    def __rtruediv__(self, other: _Operand) -> Expression:
        return self._graph.apply("divide", other, self)

    def __pow__(self, other: _Operand) -> Expression:
        return _power(self, other)

    def __rpow__(self, other: _Operand) -> Expression:
        return _power(other, self)

    def __matmul__(self, other: _Operand) -> Expression:
        return _matmul(self, other)

    def __rmatmul__(self, other: _Operand) -> Expression:
        return _matmul(other, self)

    def __neg__(self) -> Expression:
        return self._graph.apply("negative", self)

    def __pos__(self) -> Expression:
        return self

    def __abs__(self) -> Expression:
        return self._graph.apply("absolute", self)

    # ── NumPy methods ───────────────────────────────────────────────

    def sum(self, axis: int | None = None) -> Expression:
        """The sum of the entries, or along an axis of a matrix."""
        return _sum(self, axis)

    def mean(self, axis: int | None = None) -> Expression:
        """The mean of the entries, or along an axis of a matrix."""
        return _mean(self, axis)

    def dot(self, other: _Operand) -> Expression:
        """The product of linear algebra, as ``np.dot``."""
        return _dot(self, other)

    def trace(self) -> Expression:
        """The sum of the diagonal entries of a matrix."""
        return _trace(self)

    def transpose(self) -> Expression:
        """The transpose."""
        return _transpose(self)

    # ── Indexing ────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a scalar")
        return self.shape[0]

    def __iter__(self) -> Iterator[Expression]:
        return (self[i] for i in range(len(self)))

    def __getitem__(self, key: object) -> Expression:
        native, node = self._graph.native, self._node
        if self.ndim == 0:
            raise IndexError("a scalar cannot be indexed")
        if self.ndim == 1:
            return Expression(self._graph, native.element(node, _index(key, self.shape[0], 0)))
        rows, cols = self.shape
        row, col = key if isinstance(key, tuple) and len(key) == 2 else (key, slice(None))
        if _is_full(row) and _is_full(col):
            return self
        if _is_full(col):
            return Expression(self._graph, native.row(node, _index(row, rows, 0)))
        j = _index(col, cols, 1)
        if _is_full(row):
            return Expression(self._graph, native.column(node, j))
        return Expression(self._graph, native.matrix_element(node, _index(row, rows, 0), j))

    # ── Values, unknown while tracing ───────────────────────────────

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "the value of an expression is unknown while tracing: "
            "the cost function cannot branch on it"
        )

    def __float__(self) -> NoReturn:
        raise TypeError("the value of an expression is unknown while tracing")

    def __array__(self, dtype: object = None, copy: object = None) -> NoReturn:
        raise TypeError(
            "the value of an expression is unknown while tracing: "
            "it cannot be converted to an array"
        )

    # ── NumPy protocols ─────────────────────────────────────────────

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.matmul:
            return _matmul(*inputs)
        if ufunc is np.positive:
            return inputs[0]
        if ufunc.__name__ not in _native.OPERATIONS:
            raise TypeError(f"np.{ufunc.__name__} is not supported by traced cost functions")
        return self._graph.apply(ufunc.__name__, *inputs)

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Collection[type],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        function = _FUNCTIONS.get(func)
        if function is None or not all(issubclass(t, (Expression, np.ndarray)) for t in types):
            return NotImplemented
        return function(*args, **kwargs)


_Operand: TypeAlias = Expression | ArrayLike
"""An operand of the operations: an expression or a constant."""


def trace(cost: Callable[[Expression], object], shape: tuple[int, ...]) -> _native.Problem:
    """The problem of minimising `cost` over the points of `shape`."""
    graph = _Graph()
    loss = cost(graph.input(shape))
    if not isinstance(loss, Expression) or loss._graph is not graph:
        raise TypeError(
            "the cost function must return a value computed from its argument, "
            f"got {type(loss).__name__}"
        )
    if loss.shape != ():
        raise ValueError(f"the cost function must return a scalar, got shape {loss.shape}")
    name = getattr(cost, "__qualname__", type(cost).__name__)
    return graph.native.build_problem(loss._node, name)


# ── Operations ──────────────────────────────────────────────────────────


def _graph(*operands: _Operand) -> _Graph:
    """The graph of the first expression among `operands`."""
    return next(o._graph for o in operands if isinstance(o, Expression))


def _shape(value: _Operand) -> tuple[int, ...]:
    return value.shape if isinstance(value, Expression) else np.shape(value)


def _is_two(value: _Operand) -> bool:
    """Whether `value` is the constant 2."""
    return not isinstance(value, Expression) and np.shape(value) == () and value == 2


def _power(a: _Operand, b: _Operand) -> Expression:
    # x² is recorded as a square, one product per entry.
    if _is_two(b):
        return _graph(a).apply("square", a)
    return _graph(a, b).apply("power", a, b)


def _matmul(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    match len(_shape(a)), len(_shape(b)):
        case (1, 1):
            return graph.apply("dot", a, b)
        case (2, 1):
            return graph.apply("mat_vec", a, b)
        case (1, 2):
            # vᵀB = Bᵀv
            return graph.apply("mat_t_vec", b, a)
        case (2, 2):
            return graph.apply("matmul", a, b)
        case _:
            raise ValueError("matmul: the operands must be vectors or matrices, use * for scalars")


def _dot(a: _Operand, b: _Operand) -> Expression:
    if _shape(a) == () or _shape(b) == ():
        return _graph(a, b).apply("multiply", a, b)
    return _matmul(a, b)


def _vdot(a: _Operand, b: _Operand) -> Expression:
    return _graph(a, b).apply("dot", a, b)


def _outer(a: _Operand, b: _Operand) -> Expression:
    return _graph(a, b).apply("outer", a, b)


def _axis(x: Expression, axis: int | None, name: str) -> int | None:
    """`axis` as 0 or 1 for a matrix; None for all the entries."""
    if axis is None or (x.ndim == 1 and axis in (0, -1)):
        return None
    if x.ndim == 2 and axis in (0, 1, -1, -2):
        return axis % 2
    raise TypeError(f"{name}: the axis must be None, or 0 or 1 for a matrix, got {axis}")


def _sum(x: Expression, axis: int | None = None) -> Expression:
    match _axis(x, axis, "sum"):
        case None:
            return x._graph.apply("sum", x)
        case 0:
            return x._graph.apply("column_sums", x)
        case _:
            return x._graph.apply("row_sums", x)


def _mean(x: Expression, axis: int | None = None) -> Expression:
    axis = _axis(x, axis, "mean")
    count = int(np.prod(x.shape)) if axis is None else x.shape[axis]
    return x._graph.apply("divide", _sum(x, axis), float(count))


def _trace(x: Expression) -> Expression:
    if x.ndim != 2:
        raise ValueError(f"trace: the operand must be a matrix, got shape {x.shape}")
    rows, cols = x.shape
    if rows == cols:
        return x._graph.apply("trace", x)
    return x._graph.apply("dot", x, np.eye(rows, cols))


def _transpose(x: Expression) -> Expression:
    return x._graph.apply("transpose", x) if x.ndim == 2 else x


def _norm(x: Expression, ord: None = None) -> Expression:
    if ord is not None:
        raise TypeError("norm: only the Euclidean and Frobenius norms are supported")
    return x._graph.apply("norm", x)


def _index(key: object, size: int, axis: int) -> int:
    """The integer `key` as an index in [0, size), negative from the end."""
    if isinstance(key, slice):
        raise TypeError("expressions are indexed by integers and full slices ':' only")
    try:
        i = operator.index(key)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError("expressions are indexed by integers and full slices ':' only") from None
    if not -size <= i < size:
        raise IndexError(f"index {i} is out of bounds for axis {axis} with size {size}")
    return i % size


def _is_full(key: object) -> bool:
    """Whether `key` is the full slice ``:``."""
    return isinstance(key, slice) and key == slice(None)


def _shape_of(x: Expression) -> tuple[int, ...]:
    return x.shape


def _ndim_of(x: Expression) -> int:
    return x.ndim


_FUNCTIONS: dict[Callable[..., Any], Callable[..., Any]] = {
    np.dot: _dot,
    np.vdot: _vdot,
    np.outer: _outer,
    np.sum: _sum,
    np.mean: _mean,
    np.trace: _trace,
    np.transpose: _transpose,
    np.linalg.norm: _norm,
    np.shape: _shape_of,
    np.ndim: _ndim_of,
}
