"""Cost functions written with NumPy, traced into graphs evaluated in Rust.

Each cost function below is written once: applied to arrays, NumPy computes
it; given to `minimize`, it is traced. The value of the traced cost is
checked against NumPy, and the norm of its gradient against central finite
differences of the NumPy function, whose error is about ε^(2/3) ≈ 4e-11
relative, hence the tolerance of 1e-7. The derivatives of the operations
themselves are tested in Rust, in the `riemannopt-autodiff` crate.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import riemannopt as ro
from riemannopt import _native
from support import (
    MATRIX_MODELS,
    ROUNDING,
    VECTOR_MODELS,
    Array,
    Model,
    evaluate,
    unit_columns,
)

GRADIENT_TOLERANCE = 1e-7

# Constants of the costs, drawn once with a fixed seed. A is not symmetric.
_draw = np.random.default_rng(seed=1).standard_normal
C, D, K = _draw(4), _draw(4), 0.7
M, E = _draw((3, 4)), _draw(3)
A = _draw((4, 4))
P, P2 = _draw((4, 3)), _draw((4, 3))
Q, S = _draw((2, 4)), _draw((2, 3))
R, T = _draw((3, 2)), _draw((4, 2))
W = _draw(3)

# The costs take an expression when traced and an array when NumPy computes
# them: their argument and value are typed `Any`.
Cost = Callable[[Any], Any]


def finite_difference_gradient(f: Callable[[Array], float], x: Array) -> Array:
    """∇f(x) by central differences with steps ε^(1/3) max(1, |xᵢ|)."""
    gradient = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        h = np.finfo(float).eps ** (1 / 3) * max(1.0, abs(float(x[index])))
        plus, minus = x.copy(), x.copy()
        plus[index] += h
        minus[index] -= h
        gradient[index] = (f(plus) - f(minus)) / (2 * h)
    return gradient


VECTOR_COSTS: dict[str, Cost] = {
    # Operators
    "add": lambda x: (x + C) @ D,
    "add-reflected": lambda x: (C + x) @ D,
    "add-scalar": lambda x: (x + K) @ D,
    "add-scalar-expression": lambda x: (x + x @ C) @ D,
    "subtract": lambda x: (x - C) @ D,
    "subtract-reflected": lambda x: (C - x) @ D,
    "subtract-scalar-reflected": lambda x: (K - x) @ D,
    "multiply": lambda x: (x * C) @ D,
    "multiply-scalar": lambda x: (K * x) @ D,
    "multiply-scalar-expression": lambda x: (x * (x @ C)) @ D,
    "divide-scalar": lambda x: (x / K) @ D,
    "divide-scalar-expression": lambda x: (x / (x @ x)) @ D,
    "power-2": lambda x: (x**2) @ D,
    "power-3": lambda x: (x**3) @ D,
    "negative": lambda x: (-x) @ D,
    "positive": lambda x: (+x) @ D,
    "matmul-vector": lambda x: x @ C,
    "matmul-matrix-vector": lambda x: (M @ x) @ E,
    "matmul-vector-matrix": lambda x: (x @ A) @ D,
    "quadratic-form": lambda x: x @ A @ x,
    "transpose": lambda x: x.T @ C,
    # Scalars
    "scalar-arithmetic": lambda x: (x @ C) * (x @ x) - (x @ D) / (x @ x) + K,
    "scalar-reflected": lambda x: K - K / (x @ x) + K * (x @ C),
    "scalar-power": lambda x: (x @ x) ** K,
    "scalar-power-reflected": lambda x: 1.5 ** (x @ C),
    "scalar-power-expression": lambda x: (x @ x) ** (x @ C),
    "abs": lambda x: abs(x @ C),
    "np.abs": lambda x: np.abs(x @ C),
    "np.exp": lambda x: np.exp(x @ C),
    "np.log": lambda x: np.log(x @ x),
    "np.sqrt": lambda x: np.sqrt(x @ x),
    "np.sin": lambda x: np.sin(x @ C),
    "np.cos": lambda x: np.cos(x @ C),
    "np.tanh": lambda x: np.tanh(x @ C),
    # Entry-wise functions of a vector
    "np.exp-vector": lambda x: np.exp(x) @ D,
    "np.expm1-vector": lambda x: np.expm1(x) @ D,
    "np.log-vector": lambda x: np.log(x * x + 1) @ D,
    "np.log1p-vector": lambda x: np.log1p(x * x) @ D,
    "np.sqrt-vector": lambda x: np.sqrt(x * x + 1) @ D,
    "np.sin-vector": lambda x: np.sin(x) @ D,
    "np.cos-vector": lambda x: np.cos(x) @ D,
    "np.tanh-vector": lambda x: np.tanh(x) @ D,
    "abs-vector": lambda x: abs(x) @ D,
    "divide-vector": lambda x: (C / x) @ D,
    "power-vector": lambda x: ((x * x + 1) ** 0.5) @ D,
    "power-expression": lambda x: ((x * x + 1) ** (x @ C)) @ D,
    "power-reflected": lambda x: (2.0**x) @ D,
    "np.maximum": lambda x: np.maximum(x, 0.3) @ D,
    "np.minimum": lambda x: np.minimum(C, x) @ D,
    "np.logaddexp": lambda x: np.logaddexp(0, x) @ D,
    # NumPy functions and methods
    "np.add": lambda x: np.add(C, x) @ D,
    "np.multiply": lambda x: np.multiply(x, C) @ D,
    "np.matmul": lambda x: np.matmul(A, x) @ D,
    "np.square": lambda x: np.square(x) @ D,
    "np.dot": lambda x: np.dot(x, C),
    "np.vdot": lambda x: np.vdot(C, x),
    "np.sum": lambda x: np.sum(x * C),
    "np.linalg.norm": lambda x: np.linalg.norm(x),
    "np.mean": lambda x: np.mean(x * C),
    "np.outer": lambda x: np.vdot(np.outer(x, C), A),
    "dot": lambda x: x.dot(C),
    "sum": lambda x: (x * C).sum(),
    "mean": lambda x: (x * C).mean(),
    # Indexing
    "index": lambda x: x[0] * x[3] - x[-1],
    "iterate": lambda x: sum(xi * ci for xi, ci in zip(x, C, strict=True)),
}


MATRIX_COSTS: dict[str, Cost] = {
    # Operators
    "add": lambda x: np.vdot(x + P, P2),
    "add-scalar": lambda x: np.vdot(K + x, P),
    "subtract": lambda x: np.vdot(P - x, P2),
    "multiply-scalar": lambda x: np.vdot(K * x, P),
    "multiply-scalar-expression": lambda x: np.vdot(np.vdot(x, P2) * x, P),
    "divide-scalar": lambda x: np.vdot(x / K, P),
    "negative": lambda x: np.vdot(-x, P),
    "multiply": lambda x: np.vdot(x * P2, P),
    "divide": lambda x: np.vdot(P / (x * x + 1), P2),
    "power-2": lambda x: np.vdot(x**2, P),
    "matmul-left": lambda x: np.vdot(Q @ x, S),
    "matmul-right": lambda x: np.vdot(x @ R, T),
    "matmul-matrix-vector": lambda x: (x @ W) @ D,
    "matmul-vector-matrix": lambda x: (D @ x) @ W,
    "transpose": lambda x: np.vdot(x.T, P.T),
    # NumPy functions and methods
    "np.vdot": lambda x: np.vdot(x, P),
    "np.dot": lambda x: np.vdot(np.dot(Q, x), S),
    "np.transpose": lambda x: np.vdot(np.transpose(x), P.T),
    "np.trace": lambda x: np.trace(x.T @ A @ x),
    "np.trace-rectangular": lambda x: np.trace(x),
    "np.sum": lambda x: np.sum(x @ R),
    "np.sum-axis-0": lambda x: np.sum(x, axis=0) @ W,
    "np.sum-axis-1": lambda x: np.sum(x, axis=1) @ D,
    "np.mean-axis--1": lambda x: np.mean(x, axis=-1) @ D,
    "np.exp": lambda x: np.sum(np.exp(x)),
    "np.maximum": lambda x: np.vdot(np.maximum(x, P), P2),
    "np.logaddexp": lambda x: np.sum(np.logaddexp(x, P)),
    # Constant on the oblique manifold for A = I: the columns of AX.
    "column-norms": lambda x: np.sum(np.sqrt(np.sum((A @ x) ** 2, axis=0))),
    "np.linalg.norm": lambda x: np.linalg.norm(x @ R),
    "trace": lambda x: (x.T @ A @ x).trace(),
    "transpose-method": lambda x: np.vdot(x.transpose(), P.T),
    # Indexing
    "entry": lambda x: x[1, 2] * x[0, 0],
    "row": lambda x: x[1] @ W,
    "row-slice": lambda x: x[-1, :] @ W,
    "column": lambda x: x[:, 2] @ D,
    "full-slice": lambda x: np.vdot(x[:, :], P),
}


@pytest.mark.parametrize("cost", VECTOR_COSTS.values(), ids=VECTOR_COSTS.keys())
def test_vector_operations(cost: Cost, rng: np.random.Generator) -> None:
    # On ℝ⁴ the Riemannian gradient is the Euclidean one.
    x = rng.standard_normal(4)
    value, gradient_norm = evaluate(cost, ro.Euclidean(4), x)
    assert value == pytest.approx(cost(x), rel=ROUNDING)
    expected = np.linalg.norm(finite_difference_gradient(cost, x))
    assert gradient_norm == pytest.approx(expected, rel=GRADIENT_TOLERANCE)


@pytest.mark.parametrize("cost", MATRIX_COSTS.values(), ids=MATRIX_COSTS.keys())
def test_matrix_operations(cost: Cost, rng: np.random.Generator) -> None:
    # The oblique manifold, a Riemannian submanifold of ℝ⁴ˣ³: its gradient
    # is the projection of the Euclidean one onto the tangent space.
    x = unit_columns(rng.standard_normal((4, 3)))
    value, gradient_norm = evaluate(cost, ro.Oblique(4, 3), x)
    assert value == pytest.approx(cost(x), rel=ROUNDING)
    g = finite_difference_gradient(cost, x)
    expected = np.linalg.norm(g - x * np.sum(x * g, axis=0))
    assert gradient_norm == pytest.approx(expected, rel=GRADIENT_TOLERANCE)


# The ufuncs of the engine: those of NumPy that `_native.OPERATIONS` names,
# matmul aside, which applies to vectors and matrices alike.
UFUNCS = sorted(
    name
    for name in _native.OPERATIONS
    if isinstance(getattr(np, name, None), np.ufunc) and name != "matmul"
)


@pytest.mark.parametrize("name", UFUNCS)
def test_every_ufunc_of_the_engine_is_traced(name: str, rng: np.random.Generator) -> None:
    # Entries in [0.5, 2], in the domain of every function, and distinct
    # from those of the second operand.
    ufunc: np.ufunc = getattr(np, name)
    second = rng.uniform(0.5, 2.0, 4)

    def cost(x: Any) -> Any:
        y = ufunc(x) if ufunc.nin == 1 else ufunc(x, second)
        return np.vdot(y, D)

    x = rng.uniform(0.5, 2.0, 4)
    value, gradient_norm = evaluate(cost, ro.Euclidean(4), x)
    assert value == pytest.approx(cost(x), rel=ROUNDING)
    expected = np.linalg.norm(finite_difference_gradient(cost, x))
    assert gradient_norm == pytest.approx(expected, rel=GRADIENT_TOLERANCE)


def test_the_engine_has_the_elementary_ufuncs() -> None:
    assert set(UFUNCS) >= {
        "add",
        "subtract",
        "multiply",
        "divide",
        "power",
        "negative",
        "absolute",
        "square",
        "sqrt",
        "exp",
        "log",
        "sin",
        "cos",
        "tanh",
        "maximum",
        "minimum",
        "logaddexp",
    }


@pytest.mark.parametrize("model", VECTOR_MODELS, ids=str)
def test_traced_costs_of_vectors_match_the_built_in_problems(
    model: Model, rng: np.random.Generator
) -> None:
    a = rng.standard_normal((6, 6))
    x = model.draw(rng)
    traced = evaluate(lambda x: x @ a @ x, model.manifold, x)
    expected = evaluate(ro.problems.RayleighQuotient(a), model.manifold, x)
    assert traced == pytest.approx(expected, rel=ROUNDING)


@pytest.mark.parametrize("model", MATRIX_MODELS, ids=str)
def test_traced_costs_of_matrices_match_the_built_in_problems(
    model: Model, rng: np.random.Generator
) -> None:
    n, _ = model.shape
    a = rng.standard_normal((n, n))
    x = model.draw(rng)
    traced = evaluate(lambda x: -np.trace(x.T @ a @ x), model.manifold, x)
    expected = evaluate(ro.problems.BrockettCost(a), model.manifold, x)
    assert traced == pytest.approx(expected, rel=ROUNDING)


# ── Tracing ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("manifold", [ro.Sphere(5), ro.Stiefel(5, 2)], ids=["vectors", "matrices"])
def test_the_cost_function_is_called_once_on_an_expression_of_the_points(
    manifold: ro.Manifold,
) -> None:
    arguments: list[ro.Expression] = []
    shape = manifold.point_shape
    weights = np.arange(1.0, 1.0 + math.prod(shape)).reshape(shape)

    def cost(x: ro.Expression) -> Any:
        arguments.append(x)
        return np.vdot(x, weights)

    result = ro.minimize(cost, manifold, max_iterations=50)
    assert result.iterations > 1
    [x] = arguments
    assert isinstance(x, ro.Expression)
    assert x.shape == manifold.point_shape
    assert x.ndim == len(manifold.point_shape)
    assert repr(x) == f"Expression(shape={manifold.point_shape})"


def test_values_the_cost_does_not_depend_on_change_nothing() -> None:
    def cost(x: Any) -> Any:
        return x @ (A + A.T) @ x

    def with_unused_values(x: Any) -> Any:
        np.exp(np.sum(x))
        _ = x - np.ones((4, 4)) @ x
        return cost(x)

    plain, pruned = (
        ro.minimize(c, ro.Sphere(4), unit_columns(C)) for c in (cost, with_unused_values)
    )
    np.testing.assert_array_equal(pruned.point, plain.point)
    assert pruned.iterations == plain.iterations


def test_len_and_iteration() -> None:
    def cost(x: ro.Expression) -> ro.Expression:
        assert len(x) == 4
        assert len(list(x)) == 4
        with pytest.raises(TypeError, match="len\\(\\) of a scalar"):
            len(x @ C)
        return x @ C

    ro.minimize(cost, ro.Euclidean(4), max_iterations=0)


# ── Errors ────────────────────────────────────────────────────────────


def trace(cost: Cost, manifold: ro.Manifold) -> None:
    """Traces `cost` on the points of `manifold`."""
    ro.minimize(cost, manifold, max_iterations=0)


VECTOR = ro.Euclidean(4)
MATRIX = ro.Stiefel(4, 3)


@pytest.mark.parametrize(
    ("cost", "manifold", "message"),
    [
        pytest.param(
            lambda x: np.sum(np.arctan(x)),
            VECTOR,
            "np.arctan is not supported by traced cost functions",
            id="np.arctan",
        ),
        pytest.param(
            lambda x: np.sum(x, axis=2) @ W,
            MATRIX,
            "sum: the axis must be None, or 0 or 1 for a matrix, got 2",
            id="np.sum(axis=2)",
        ),
        pytest.param(
            lambda x: np.mean(x, axis=1),
            VECTOR,
            "mean: the axis must be None, or 0 or 1 for a matrix, got 1",
            id="np.mean(axis=1)",
        ),
        pytest.param(
            lambda x: np.linalg.norm(x, ord=1),
            VECTOR,
            "norm: only the Euclidean and Frobenius norms are supported",
            id="np.linalg.norm(ord=1)",
        ),
        pytest.param(
            lambda x: np.max(x),
            VECTOR,
            "no implementation found for 'numpy.max'",
            id="np.max",
        ),
        pytest.param(
            lambda x: x[1:3] @ np.ones(2),
            VECTOR,
            "expressions are indexed by integers and full slices ':' only",
            id="slice",
        ),
        pytest.param(
            lambda x: x[[0, 1]] @ np.ones(2),
            VECTOR,
            "expressions are indexed by integers and full slices ':' only",
            id="fancy-index",
        ),
    ],
)
def test_unsupported_operations_raise_type_error(
    cost: Cost, manifold: ro.Manifold, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        trace(cost, manifold)


@pytest.mark.parametrize(
    ("cost", "manifold", "message"),
    [
        pytest.param(
            lambda x: (x + np.ones(3)) @ C,
            VECTOR,
            r"add: incompatible shapes \(4,\) and \(3,\)",
            id="add",
        ),
        pytest.param(
            lambda x: np.vdot(x * np.ones(3), P),
            MATRIX,
            r"multiply: incompatible shapes \(4, 3\) and \(3,\)",
            id="multiply",
        ),
        pytest.param(
            lambda x: x @ np.ones(3),
            VECTOR,
            r"dot: incompatible shapes \(4,\) and \(3,\)",
            id="matmul-vectors",
        ),
        pytest.param(
            lambda x: np.sum(x @ x),
            MATRIX,
            r"matmul: incompatible shapes \(4, 3\) and \(4, 3\)",
            id="matmul-matrices",
        ),
        pytest.param(
            lambda x: np.sum(x @ np.ones(4)),
            MATRIX,
            r"mat_vec: incompatible shapes \(4, 3\) and \(4,\)",
            id="matmul-matrix-vector",
        ),
        pytest.param(
            lambda x: x @ C @ 2.0,
            VECTOR,
            "matmul: the operands must be vectors or matrices, use \\* for scalars",
            id="matmul-scalar",
        ),
        pytest.param(
            lambda x: np.sum(np.outer(x, np.ones((2, 2)))),
            VECTOR,
            r"outer takes a vector, got shape \(2, 2\)",
            id="outer",
        ),
        pytest.param(
            lambda x: np.trace(x),
            VECTOR,
            r"trace: the operand must be a matrix, got shape \(4,\)",
            id="trace",
        ),
        pytest.param(
            lambda x: np.vdot(x, np.ones(3)),
            VECTOR,
            r"dot: incompatible shapes \(4,\) and \(3,\)",
            id="vdot",
        ),
        pytest.param(
            lambda x: (x + np.ones((2, 2, 2))) @ C,
            VECTOR,
            r"constants have at most 2 dimensions, got shape \[2, 2, 2\]",
            id="3-D-constant",
        ),
        pytest.param(
            lambda x: x,
            VECTOR,
            r"the cost function must return a scalar, got shape \(4,\)",
            id="vector-cost",
        ),
    ],
)
def test_incompatible_shapes_raise_value_error(
    cost: Cost, manifold: ro.Manifold, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        trace(cost, manifold)


@pytest.mark.parametrize(
    ("cost", "error", "message"),
    [
        pytest.param(
            lambda x: x[4], IndexError, "index 4 is out of bounds for axis 0 with size 4", id="x[4]"
        ),
        pytest.param(lambda x: x[-5], IndexError, "index -5 is out of bounds", id="x[-5]"),
        pytest.param(lambda x: (x @ C)[0], IndexError, "a scalar cannot be indexed", id="scalar"),
    ],
)
def test_indices_out_of_range_raise_index_error(
    cost: Cost, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        trace(cost, VECTOR)


@pytest.mark.parametrize(
    ("cost", "message"),
    [
        pytest.param(
            lambda x: x @ C if x[0] > 0 else -(x @ C),
            "'>' not supported",
            id="comparison",
        ),
        pytest.param(
            lambda x: x @ C if bool(x @ D) else -(x @ C),
            "the value of an expression is unknown while tracing: "
            "the cost function cannot branch on it",
            id="bool",
        ),
        pytest.param(
            lambda x: math.exp(x @ C),
            "the value of an expression is unknown while tracing",
            id="math.exp",
        ),
        pytest.param(
            lambda x: np.asarray(x) @ C,
            "it cannot be converted to an array",
            id="np.asarray",
        ),
    ],
)
def test_the_value_of_an_expression_is_unknown(cost: Cost, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        trace(cost, VECTOR)


@pytest.mark.parametrize(
    ("cost", "name"),
    [
        (lambda x: 1.0, "float"),
        (lambda x: np.float64(1.0), "float64"),
        (lambda x: None, "NoneType"),
    ],
    ids=["float", "np.float64", "None"],
)
def test_the_cost_must_depend_on_its_argument(cost: Cost, name: str) -> None:
    with pytest.raises(
        TypeError,
        match=f"the cost function must return a value computed from its argument, got {name}",
    ):
        trace(cost, VECTOR)


def test_expressions_of_another_trace_are_rejected() -> None:
    leaked: list[ro.Expression] = []

    def leak(x: ro.Expression) -> ro.Expression:
        leaked.append(x)
        return x @ C

    trace(leak, VECTOR)
    with pytest.raises(ValueError, match="the expression comes from the tracing of another cost"):
        trace(lambda x: x @ leaked[0], VECTOR)
    with pytest.raises(
        ValueError, match="the expression comes from a cost function already traced"
    ):
        trace(lambda x: leaked[0] @ C, VECTOR)
    with pytest.raises(TypeError, match="must return a value computed from its argument"):
        trace(lambda x: leaked[0], VECTOR)


def test_exceptions_of_the_cost_function_propagate() -> None:
    def cost(x: ro.Expression) -> ro.Expression:
        raise LookupError("raised by the cost")

    with pytest.raises(LookupError, match="raised by the cost"):
        trace(cost, VECTOR)


def test_the_cost_must_be_a_problem_or_a_function() -> None:
    with pytest.raises(
        TypeError,
        match=r"the cost must be a problem of riemannopt\.problems or a function, got int",
    ):
        ro.minimize(42, VECTOR)  # type: ignore[arg-type]
