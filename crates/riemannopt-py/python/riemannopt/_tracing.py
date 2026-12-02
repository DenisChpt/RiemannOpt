"""Tracing of cost functions written with NumPy.

``minimize`` calls a cost function once, on an ``Expression`` standing for
the point. The operations applied to it are recorded into a graph, which
the solver then evaluates and differentiates in Rust at every iteration,
without calling back into Python.

Operations on constants alone are computed by NumPy while tracing; those
that involve the point are recorded with their constant operands, which the
graph copies. A constant matrix multiplied on the left by a vector is
recorded transposed, so that the graph computes Aᵀv without transposing.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Collection, Iterator
from typing import Any, NoReturn, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from riemannopt import _native

_Var: TypeAlias = _native.ScalarVar | _native.VectorVar | _native.MatrixVar

_SUFFIX = ("s", "v", "m")
"""The suffix of the graph operations on scalars, vectors and matrices."""


class _Graph:
    """The graph of a cost function being traced."""

    def __init__(self) -> None:
        self.native = _native.Graph()
        # The constants recorded, by the identity of the value they come
        # from; the value is kept alive so that its identity stays unique.
        self._constants: dict[int, tuple[object, Expression]] = {}

    def input(self, shape: tuple[int, ...]) -> Expression:
        if len(shape) == 1:
            return Expression(self, self.native.input_vector(shape[0]))
        rows, cols = shape
        return Expression(self, self.native.input_matrix(rows, cols))

    def lift(self, value: _Operand) -> Expression:
        """`value` as an expression of this graph: constants are recorded."""
        if isinstance(value, Expression):
            if value._graph is not self:
                raise ValueError("the expression comes from the tracing of another cost function")
            return value
        cached = self._constants.get(id(value))
        if cached is not None:
            return cached[1]
        array = np.asarray(value, dtype=np.float64)
        var: _Var
        if array.ndim == 0:
            var = self.native.constant_scalar(float(array))
        elif array.ndim == 1:
            var = self.native.constant_vector(array)
        elif array.ndim == 2:
            var = self.native.constant_matrix(array)
        else:
            raise ValueError(f"constants have at most 2 dimensions, got shape {array.shape}")
        expression = Expression(self, var)
        self._constants[id(value)] = (value, expression)
        return expression

    def apply(self, operation: str, *operands: Expression) -> Expression:
        var = getattr(self.native, operation)(*(operand._var for operand in operands))
        return Expression(self, var)


class Expression:
    """A value of a cost function being traced: the point, or a value computed from it.

    ``minimize`` calls a cost function written in Python once, on an
    expression standing for the point, and records the operations applied
    to it; NumPy arrays and numbers are constants. Expressions support:

    - the operators ``+``, ``-``, ``*``, ``/``, ``**`` and ``@``, the
      attributes ``T``, ``shape`` and ``ndim``, and the methods ``sum``,
      ``dot``, ``trace`` and ``transpose``;
    - indexing by integers: ``x[i]``, ``X[i, j]``, the rows ``X[i]`` and
      the columns ``X[:, j]``;
    - the NumPy functions ``exp``, ``log``, ``sqrt``, ``sin``, ``cos`` and
      ``abs`` of scalars, and ``square``, ``matmul``, ``dot``, ``vdot``,
      ``sum``, ``trace``, ``transpose`` and ``linalg.norm``.

    Arrays add and subtract with arrays of the same shape and with
    scalars; they are multiplied and divided by scalars, and vectors are
    also multiplied entry-wise, which gives their powers by positive
    integers. The value of an expression is unknown while tracing: the
    cost function cannot branch on it.
    """

    __slots__ = ("_graph", "_var", "shape")
    __module__ = "riemannopt"

    shape: tuple[int, ...]
    """The shape of the value, as a NumPy shape."""

    def __init__(self, graph: _Graph, var: _Var) -> None:
        self._graph = graph
        self._var = var
        self.shape = var.shape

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
        return _add(self, other)

    def __radd__(self, other: _Operand) -> Expression:
        return _add(other, self)

    def __sub__(self, other: _Operand) -> Expression:
        return _add(self, other, subtract=True)

    def __rsub__(self, other: _Operand) -> Expression:
        return _add(other, self, subtract=True)

    def __mul__(self, other: _Operand) -> Expression:
        return _multiply(self, other)

    def __rmul__(self, other: _Operand) -> Expression:
        return _multiply(other, self)

    def __truediv__(self, other: _Operand) -> Expression:
        return _divide(self, other)

    def __rtruediv__(self, other: _Operand) -> Expression:
        return _divide(other, self)

    def __pow__(self, other: _Operand) -> Expression:
        return _power(self, other)

    def __rpow__(self, other: _Operand) -> Expression:
        return _power(other, self)

    def __matmul__(self, other: _Operand) -> Expression:
        return _matmul(self, other)

    def __rmatmul__(self, other: _Operand) -> Expression:
        return _matmul(other, self)

    def __neg__(self) -> Expression:
        return self._graph.apply(f"neg_{_SUFFIX[self.ndim]}", self)

    def __pos__(self) -> Expression:
        return self

    def __abs__(self) -> Expression:
        return _scalar_function("abs", "abs_s", self)

    # ── NumPy methods ───────────────────────────────────────────────

    def sum(self) -> Expression:
        """The sum of the entries."""
        return _sum(self)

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
        graph = self._graph
        if self.ndim == 0:
            raise IndexError("a scalar cannot be indexed")
        if self.ndim == 1:
            return graph.apply("dot", self, graph.lift(_basis(self.shape[0], key)))
        rows, cols = self.shape
        row, col = key if isinstance(key, tuple) and len(key) == 2 else (key, slice(None))
        if _is_full(col):
            if _is_full(row):
                return self
            # The row i is Xᵀeᵢ.
            transposed = graph.apply("transpose_m", self)
            return graph.apply("mat_vec", transposed, graph.lift(_basis(rows, row)))
        column = graph.apply("mat_vec", self, graph.lift(_basis(cols, col)))
        return column if _is_full(row) else column[row]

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
        function = _UFUNCS.get(ufunc)
        if method != "__call__" or kwargs or function is None:
            return NotImplemented
        return function(*inputs)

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
    if not isinstance(loss._var, _native.ScalarVar):
        raise ValueError(f"the cost function must return a scalar, got shape {loss.shape}")
    name = getattr(cost, "__qualname__", type(cost).__name__)
    return graph.native.build_problem(loss._var, name)


# ── Operations ──────────────────────────────────────────────────────────


def _graph(*operands: _Operand) -> _Graph:
    """The graph of the first expression among `operands`."""
    return next(o._graph for o in operands if isinstance(o, Expression))


def _shape(value: _Operand) -> tuple[int, ...]:
    return value.shape if isinstance(value, Expression) else np.shape(value)


def _constant(scalar: ArrayLike) -> float:
    """The value of a constant scalar."""
    return float(np.asarray(scalar, dtype=np.float64))


def _mismatch(a: _Operand, b: _Operand) -> ValueError:
    return ValueError(
        f"operands of shapes {_shape(a)} and {_shape(b)}: arrays combine entry-wise "
        "with arrays of the same shape and with scalars"
    )


def _fill(graph: _Graph, scalar: _Operand, shape: tuple[int, ...]) -> Expression:
    """The array of `shape` whose entries are all `scalar`."""
    if isinstance(scalar, Expression):
        return _scale(scalar, graph.lift(np.ones(shape)))
    return graph.lift(np.full(shape, scalar, dtype=np.float64))


def _scale(scalar: Expression, array: Expression) -> Expression:
    return scalar._graph.apply(f"scale_{_SUFFIX[array.ndim]}", scalar, array)


def _add(a: _Operand, b: _Operand, *, subtract: bool = False) -> Expression:
    graph = _graph(a, b)
    if _shape(a) != _shape(b):
        if _shape(a) == ():
            a = _fill(graph, a, _shape(b))
        elif _shape(b) == ():
            b = _fill(graph, b, _shape(a))
        else:
            raise _mismatch(a, b)
    x, y = graph.lift(a), graph.lift(b)
    return graph.apply(f"{'sub' if subtract else 'add'}_{_SUFFIX[x.ndim]}", x, y)


def _subtract(a: _Operand, b: _Operand) -> Expression:
    return _add(a, b, subtract=True)


def _multiply(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    if _shape(a) != _shape(b) and () not in (_shape(a), _shape(b)):
        raise _mismatch(a, b)
    if len(_shape(a)) == 2 and len(_shape(b)) == 2:
        raise TypeError(
            "the entry-wise product of matrices is not supported: "
            "np.vdot(X, Y) is the sum of its entries"
        )
    x, y = graph.lift(a), graph.lift(b)
    if x.ndim == 0 and y.ndim == 0:
        return graph.apply("mul_s", x, y)
    if x.ndim == 0:
        return _scale(x, y)
    if y.ndim == 0:
        return _scale(y, x)
    return graph.apply("component_mul_v", x, y)


def _divide(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    if _shape(b) != ():
        raise TypeError("division by an array is not supported, only by a scalar")
    x = graph.lift(a)
    if x.ndim == 0:
        return graph.apply("div_s", x, graph.lift(b))
    if isinstance(b, Expression):
        return _scale(graph.apply("div_s", graph.lift(1.0), b), x)
    return _scale(graph.lift(1.0 / _constant(b)), x)


def _power(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    if _shape(b) != ():
        raise TypeError("powers with an array exponent are not supported")
    if _shape(a) == ():
        return graph.apply("pow_s", graph.lift(a), graph.lift(b))
    exponent = None if isinstance(b, Expression) else _constant(b)
    if exponent is None or not exponent.is_integer() or exponent < 1:
        raise TypeError(
            "the powers of arrays are entry-wise products: "
            "their exponent must be a positive integer constant"
        )
    x = graph.lift(a)
    result = x
    for _ in range(int(exponent) - 1):
        result = _multiply(result, x)
    return result


def _matmul(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    shape_a, shape_b = _shape(a), _shape(b)
    if not shape_a or not shape_b:
        raise ValueError("matmul: the operands must be vectors or matrices, use * for scalars")
    if shape_a[-1] != shape_b[0]:
        raise ValueError(
            f"matmul: shapes {shape_a} and {shape_b} are not aligned: "
            f"{shape_a[-1]} (dim {len(shape_a) - 1}) != {shape_b[0]} (dim 0)"
        )
    if len(shape_a) == 1 and len(shape_b) == 2:
        # vᵀB = Bᵀv: a constant B is transposed while tracing.
        if isinstance(b, Expression):
            transposed = graph.apply("transpose_m", b)
        else:
            transposed = graph.lift(np.transpose(np.asarray(b, dtype=np.float64)))
        return graph.apply("mat_vec", transposed, graph.lift(a))
    x, y = graph.lift(a), graph.lift(b)
    operation = {(1, 1): "dot", (2, 1): "mat_vec", (2, 2): "mat_mul"}[(x.ndim, y.ndim)]
    return graph.apply(operation, x, y)


def _dot(a: _Operand, b: _Operand) -> Expression:
    if _shape(a) == () or _shape(b) == ():
        return _multiply(a, b)
    return _matmul(a, b)


def _vdot(a: _Operand, b: _Operand) -> Expression:
    graph = _graph(a, b)
    if _shape(a) != _shape(b) or not _shape(a):
        raise ValueError(
            f"vdot: the operands must be arrays of the same shape, got {_shape(a)} and {_shape(b)}"
        )
    x, y = graph.lift(a), graph.lift(b)
    return graph.apply("dot" if x.ndim == 1 else "frob_dot", x, y)


def _scalar_function(name: str, operation: str, x: Expression) -> Expression:
    if x.ndim:
        raise TypeError(
            f"{name} applies to scalars only: entry-wise functions of arrays are not supported"
        )
    return x._graph.apply(operation, x)


def _square(x: Expression) -> Expression:
    return _multiply(x, x)


def _sum(x: Expression, axis: None = None) -> Expression:
    if axis is not None:
        raise TypeError("sum: only the sum of all the entries is supported")
    if x.ndim == 0:
        return x
    if x.ndim == 1:
        return x._graph.apply("sum_v", x)
    return x._graph.apply("frob_dot", x, x._graph.lift(np.ones(x.shape)))


def _trace(x: Expression) -> Expression:
    if x.ndim != 2:
        raise ValueError(f"trace: the operand must be a matrix, got shape {x.shape}")
    rows, cols = x.shape
    if rows == cols:
        return x._graph.apply("trace_m", x)
    return x._graph.apply("frob_dot", x, x._graph.lift(np.eye(rows, cols)))


def _transpose(x: Expression) -> Expression:
    return x._graph.apply("transpose_m", x) if x.ndim == 2 else x


def _norm(x: Expression, ord: None = None) -> Expression:
    if ord is not None:
        raise TypeError("norm: only the Euclidean and Frobenius norms are supported")
    if x.ndim == 0:
        return _scalar_function("abs", "abs_s", x)
    if x.ndim == 1:
        return x._graph.apply("norm_v", x)
    return x._graph.apply("sqrt_s", x._graph.apply("frob_dot", x, x))


def _basis(n: int, index: object) -> NDArray[np.float64]:
    """The vector eᵢ of ℝⁿ for the integer `index`, negative from the end."""
    if isinstance(index, slice):
        raise TypeError("expressions are indexed by integers and full slices ':' only")
    try:
        i = operator.index(index)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError("expressions are indexed by integers and full slices ':' only") from None
    if not -n <= i < n:
        raise IndexError(f"index {i} is out of bounds for size {n}")
    e = np.zeros(n)
    e[i] = 1.0
    return e


def _is_full(key: object) -> bool:
    """Whether `key` is the full slice ``:``."""
    return isinstance(key, slice) and key == slice(None)


def _ufunc_of_scalars(name: str, operation: str) -> Callable[[Expression], Expression]:
    return lambda x: _scalar_function(f"np.{name}", operation, x)


_UFUNCS: dict[np.ufunc, Callable[..., Expression]] = {
    np.add: _add,
    np.subtract: _subtract,
    np.multiply: _multiply,
    np.true_divide: _divide,
    np.power: _power,
    np.matmul: _matmul,
    np.negative: operator.neg,
    np.positive: operator.pos,
    np.square: _square,
    np.absolute: _ufunc_of_scalars("abs", "abs_s"),
    np.exp: _ufunc_of_scalars("exp", "exp_s"),
    np.log: _ufunc_of_scalars("log", "log_s"),
    np.sqrt: _ufunc_of_scalars("sqrt", "sqrt_s"),
    np.sin: _ufunc_of_scalars("sin", "sin_s"),
    np.cos: _ufunc_of_scalars("cos", "cos_s"),
}

_FUNCTIONS: dict[Callable[..., Any], Callable[..., Any]] = {
    np.dot: _dot,
    np.vdot: _vdot,
    np.sum: _sum,
    np.trace: _trace,
    np.transpose: _transpose,
    np.linalg.norm: _norm,
    np.shape: lambda x: x.shape,
    np.ndim: lambda x: x.ndim,
}
