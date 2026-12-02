"""Cost functions recorded with `AdSession`.

Each operation is checked through a loss that depends on it: the value of
the loss against NumPy, and the norm of its gradient against central finite
differences of the NumPy function. Their error is about ε^(2/3) ≈ 4e-11
relative, hence the tolerance of 1e-7. The derivatives of the operations
themselves are tested in Rust, in the `riemannopt-autodiff` crate.
"""

from collections.abc import Callable

import numpy as np
import pytest

import riemannopt as ro
from support import (
    MATRIX_MODELS,
    ROUNDING,
    VECTOR_MODELS,
    Array,
    Model,
    evaluate,
    stop_after,
    unit_columns,
)

GRADIENT_TOLERANCE = 1e-7

# Constants of the losses, drawn once with a fixed seed. A is not symmetric.
_draw = np.random.default_rng(seed=1).standard_normal
C, D, K = _draw(4), _draw(4), 0.7
M, E = _draw((3, 4)), _draw(3)
A = _draw((4, 4))
P, P2 = _draw((4, 3)), _draw((4, 3))
Q, S = _draw((2, 4)), _draw((2, 3))
R, T = _draw((3, 2)), _draw((4, 2))
W = _draw(3)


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


VectorLoss = Callable[[ro.AdSession, ro.VectorVar], ro.ScalarVar]
MatrixLoss = Callable[[ro.AdSession, ro.MatrixVar], ro.ScalarVar]


def u(s: ro.AdSession, x: ro.VectorVar) -> ro.ScalarVar:
    """The scalar xᵀC, of either sign."""
    return s.dot(x, s.constant_vector(C))


def v(s: ro.AdSession, x: ro.VectorVar) -> ro.ScalarVar:
    """The positive scalar ‖x‖²."""
    return s.norm_sq_v(x)


def against(s: ro.AdSession, y: ro.VectorVar, data: Array) -> ro.ScalarVar:
    """yᵀdata, which depends on every entry of y."""
    return s.dot(y, s.constant_vector(data))


VECTOR_OPERATIONS: dict[str, tuple[VectorLoss, Callable[[Array], float]]] = {
    "dot": (u, lambda x: float(x @ C)),
    "norm_v": (lambda s, x: s.norm_v(x), lambda x: float(np.sqrt(x @ x))),
    "norm_sq_v": (v, lambda x: float(x @ x)),
    "sum_v": (lambda s, x: s.sum_v(x), lambda x: float(x.sum())),
    "add_v": (
        lambda s, x: against(s, s.add_v(x, s.constant_vector(C)), D),
        lambda x: float((x + C) @ D),
    ),
    "sub_v": (
        lambda s, x: against(s, s.sub_v(s.constant_vector(C), x), D),
        lambda x: float((C - x) @ D),
    ),
    "component_mul_v": (
        lambda s, x: against(s, s.component_mul_v(x, s.constant_vector(C)), D),
        lambda x: float((x * C) @ D),
    ),
    "neg_v": (lambda s, x: against(s, s.neg_v(x), D), lambda x: float(-x @ D)),
    "scale_v": (
        lambda s, x: against(s, s.scale_v(u(s, x), x), D),
        lambda x: float((x @ C) * (x @ D)),
    ),
    "mat_vec": (
        lambda s, x: against(s, s.mat_vec(s.constant_matrix(M), x), E),
        lambda x: float((M @ x) @ E),
    ),
    "linear_layer": (
        lambda s, x: s.norm_sq_v(s.linear_layer(s.constant_matrix(M), x, s.constant_vector(E))),
        lambda x: float((M @ x + E) @ (M @ x + E)),
    ),
    "quad_form": (lambda s, x: s.quad_form(x, s.constant_matrix(A)), lambda x: float(x @ A @ x)),
    "add_s": (lambda s, x: s.add_s(u(s, x), s.constant_scalar(K)), lambda x: float(x @ C + K)),
    "sub_s": (lambda s, x: s.sub_s(s.constant_scalar(K), u(s, x)), lambda x: float(K - x @ C)),
    "mul_s": (lambda s, x: s.mul_s(u(s, x), v(s, x)), lambda x: float((x @ C) * (x @ x))),
    "div_s": (lambda s, x: s.div_s(u(s, x), v(s, x)), lambda x: float((x @ C) / (x @ x))),
    "pow_s": (lambda s, x: s.pow_s(v(s, x), s.constant_scalar(K)), lambda x: float((x @ x) ** K)),
    "pow_s-exponent": (
        lambda s, x: s.pow_s(s.constant_scalar(1.5), u(s, x)),
        lambda x: float(1.5 ** (x @ C)),
    ),
    "neg_s": (lambda s, x: s.neg_s(u(s, x)), lambda x: float(-(x @ C))),
    "exp_s": (lambda s, x: s.exp_s(u(s, x)), lambda x: float(np.exp(x @ C))),
    "log_s": (lambda s, x: s.log_s(v(s, x)), lambda x: float(np.log(x @ x))),
    "sqrt_s": (lambda s, x: s.sqrt_s(v(s, x)), lambda x: float(np.sqrt(x @ x))),
    "sin_s": (lambda s, x: s.sin_s(u(s, x)), lambda x: float(np.sin(x @ C))),
    "cos_s": (lambda s, x: s.cos_s(u(s, x)), lambda x: float(np.cos(x @ C))),
    "abs_s": (lambda s, x: s.abs_s(u(s, x)), lambda x: float(abs(x @ C))),
}


def frobenius(s: ro.AdSession, y: ro.MatrixVar, data: Array) -> ro.ScalarVar:
    """⟨Y, data⟩, which depends on every entry of Y."""
    return s.frob_dot(y, s.constant_matrix(data))


MATRIX_OPERATIONS: dict[str, tuple[MatrixLoss, Callable[[Array], float]]] = {
    "frob_dot": (lambda s, x: frobenius(s, x, P), lambda x: float(np.sum(x * P))),
    "add_m": (
        lambda s, x: frobenius(s, s.add_m(x, s.constant_matrix(P)), P2),
        lambda x: float(np.sum((x + P) * P2)),
    ),
    "sub_m": (
        lambda s, x: frobenius(s, s.sub_m(s.constant_matrix(P), x), P2),
        lambda x: float(np.sum((P - x) * P2)),
    ),
    "neg_m": (lambda s, x: frobenius(s, s.neg_m(x), P), lambda x: float(-np.sum(x * P))),
    "scale_m": (
        lambda s, x: frobenius(s, s.scale_m(frobenius(s, x, P2), x), P),
        lambda x: float(np.sum(x * P2) * np.sum(x * P)),
    ),
    "mat_mul-left": (
        lambda s, x: frobenius(s, s.mat_mul(s.constant_matrix(Q), x), S),
        lambda x: float(np.sum((Q @ x) * S)),
    ),
    "mat_mul-right": (
        lambda s, x: frobenius(s, s.mat_mul(x, s.constant_matrix(R)), T),
        lambda x: float(np.sum((x @ R) * T)),
    ),
    "transpose_m": (
        lambda s, x: frobenius(s, s.transpose_m(x), P.T),
        lambda x: float(np.sum(x.T * P.T)),
    ),
    "trace_m": (
        lambda s, x: s.trace_m(s.mat_mul(s.transpose_m(x), s.mat_mul(s.constant_matrix(A), x))),
        lambda x: float(np.trace(x.T @ A @ x)),
    ),
    "mat_vec": (
        lambda s, x: against(s, s.mat_vec(x, s.constant_vector(W)), D),
        lambda x: float((x @ W) @ D),
    ),
}


@pytest.mark.parametrize(
    ("loss", "reference"), VECTOR_OPERATIONS.values(), ids=VECTOR_OPERATIONS.keys()
)
def test_vector_operations(
    loss: VectorLoss, reference: Callable[[Array], float], rng: np.random.Generator
) -> None:
    s = ro.AdSession()
    problem = s.build_vector_problem(loss(s, s.input_vector(4)))
    # On ℝ⁴ the Riemannian gradient is the Euclidean one.
    x = rng.standard_normal(4)
    value, gradient_norm = evaluate(problem, ro.Euclidean(4), x)
    assert value == pytest.approx(reference(x), rel=ROUNDING)
    expected = np.linalg.norm(finite_difference_gradient(reference, x))
    assert gradient_norm == pytest.approx(expected, rel=GRADIENT_TOLERANCE)


@pytest.mark.parametrize(
    ("loss", "reference"), MATRIX_OPERATIONS.values(), ids=MATRIX_OPERATIONS.keys()
)
def test_matrix_operations(
    loss: MatrixLoss, reference: Callable[[Array], float], rng: np.random.Generator
) -> None:
    s = ro.AdSession()
    problem = s.build_matrix_problem(loss(s, s.input_matrix(4, 3)))
    # The oblique manifold, a Riemannian submanifold of ℝ⁴ˣ³: its gradient
    # is the projection of the Euclidean one onto the tangent space.
    x = unit_columns(rng.standard_normal((4, 3)))
    value, gradient_norm = evaluate(problem, ro.Oblique(4, 3), x)
    assert value == pytest.approx(reference(x), rel=ROUNDING)
    g = finite_difference_gradient(reference, x)
    expected = np.linalg.norm(g - x * np.sum(x * g, axis=0))
    assert gradient_norm == pytest.approx(expected, rel=GRADIENT_TOLERANCE)


@pytest.mark.parametrize("model", VECTOR_MODELS, ids=str)
def test_vector_problems_run_on_every_vector_manifold(
    model: Model, rng: np.random.Generator
) -> None:
    a = rng.standard_normal((6, 6))
    s = ro.AdSession()
    recorded = s.build_vector_problem(s.quad_form(s.input_vector(6), s.constant_matrix(a)))
    x = model.draw(rng)
    actual = evaluate(recorded, model.manifold, x)
    expected = evaluate(ro.problems.RayleighQuotient(a), model.manifold, x)
    assert actual == pytest.approx(expected, rel=ROUNDING)


@pytest.mark.parametrize("model", MATRIX_MODELS, ids=str)
def test_matrix_problems_run_on_every_matrix_manifold(
    model: Model, rng: np.random.Generator
) -> None:
    n, p = model.shape
    a = rng.standard_normal((n, n))
    s = ro.AdSession()
    y = s.input_matrix(n, p)
    trace = s.trace_m(s.mat_mul(s.transpose_m(y), s.mat_mul(s.constant_matrix(a), y)))
    recorded = s.build_matrix_problem(s.neg_s(trace))
    x = model.draw(rng)
    actual = evaluate(recorded, model.manifold, x)
    expected = evaluate(ro.problems.BrockettCost(a), model.manifold, x)
    assert actual == pytest.approx(expected, rel=ROUNDING)


# ── Graphs ────────────────────────────────────────────────────────────


def test_the_problem_uses_the_given_loss_not_the_last_scalar_recorded() -> None:
    s = ro.AdSession()
    x = s.input_vector(4)
    loss = s.quad_form(x, s.constant_matrix(A))
    s.norm_v(x)
    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    value, _ = evaluate(s.build_vector_problem(loss), ro.Euclidean(4), x0)
    assert value == pytest.approx(x0 @ A @ x0, rel=ROUNDING)


def test_nodes_the_loss_does_not_depend_on_change_nothing() -> None:
    def problem(unused_nodes: bool) -> ro.Problem:
        s = ro.AdSession()
        x = s.input_vector(4)
        if unused_nodes:
            s.exp_s(s.sum_v(x))
            s.constant_matrix(np.ones((2, 2)))
        return s.build_vector_problem(s.quad_form(x, s.constant_matrix(A + A.T)))

    def solve(unused_nodes: bool) -> ro.SolverResult:
        return ro.solve(ro.LBFGS(), problem(unused_nodes), ro.Sphere(4), unit_columns(C))

    plain, pruned = solve(False), solve(True)
    np.testing.assert_array_equal(pruned.point, plain.point)
    assert pruned.iterations == plain.iterations


def test_constants_are_copied_when_recorded() -> None:
    data = np.ones(4)
    s = ro.AdSession()
    loss = s.dot(s.input_vector(4), s.constant_vector(data))
    data[:] = 5.0
    value, _ = evaluate(s.build_vector_problem(loss), ro.Euclidean(4), np.ones(4))
    assert value == 4.0


def test_a_problem_outlives_its_session() -> None:
    s = ro.AdSession()
    problem = s.build_vector_problem(s.norm_sq_v(s.input_vector(4)))
    del s
    value, _ = evaluate(problem, ro.Euclidean(4), np.ones(4))
    assert value == 4.0


def test_a_session_builds_independent_problems() -> None:
    s = ro.AdSession()
    x = s.input_vector(4)
    squared = s.build_vector_problem(s.norm_sq_v(x))
    summed = s.build_vector_problem(s.sum_v(x))
    x0 = np.arange(1.0, 5.0)
    assert evaluate(squared, ro.Euclidean(4), x0)[0] == 30.0
    assert evaluate(summed, ro.Euclidean(4), x0)[0] == 10.0


def test_variable_shapes() -> None:
    s = ro.AdSession()
    x = s.input_matrix(4, 2)
    assert x.shape == (4, 2)
    assert s.transpose_m(x).shape == (2, 4)
    assert s.mat_vec(x, s.constant_vector(np.ones(2))).shape == (4,)
    assert s.trace_m(s.mat_mul(s.transpose_m(x), x)).shape == ()


# ── Errors ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (lambda s, x, m: s.dot(x, s.constant_vector(np.ones(4))), r"dot: .* \(3,\) and \(4,\)"),
        (lambda s, x, m: s.add_v(x, s.constant_vector(np.ones(2))), r"add_v: .* \(3,\) and \(2,\)"),
        (lambda s, x, m: s.mat_vec(m, x), r"mat_vec: .* \(3, 2\) and \(3,\)"),
        (lambda s, x, m: s.mat_mul(m, m), r"mat_mul: .* \(3, 2\) and \(3, 2\)"),
        (lambda s, x, m: s.add_m(m, s.transpose_m(m)), r"add_m: .* \(3, 2\) and \(2, 3\)"),
        (lambda s, x, m: s.frob_dot(m, s.transpose_m(m)), r"frob_dot: .* \(3, 2\) and \(2, 3\)"),
        (lambda s, x, m: s.trace_m(m), r"trace_m: the matrix must be square, got shape \(3, 2\)"),
        (lambda s, x, m: s.quad_form(x, m), r"quad_form: .* \(3,\) and \(3, 2\)"),
        (lambda s, x, m: s.linear_layer(m, x, x), r"linear_layer: .* \(3, 2\) and \(3,\)"),
    ],
    ids=[
        "dot",
        "add_v",
        "mat_vec",
        "mat_mul",
        "add_m",
        "frob_dot",
        "trace_m",
        "quad_form",
        "linear_layer",
    ],
)
def test_incompatible_shapes_raise_value_error(
    record: Callable[[ro.AdSession, ro.VectorVar, ro.MatrixVar], object], message: str
) -> None:
    s = ro.AdSession()
    x = s.input_vector(3)
    m = s.constant_matrix(np.ones((3, 2)))
    with pytest.raises(ValueError, match=message):
        record(s, x, m)


def test_variables_of_another_session_are_rejected() -> None:
    first, second = ro.AdSession(), ro.AdSession()
    x = first.input_vector(3)
    y = second.input_vector(3)
    with pytest.raises(ValueError, match="the variable belongs to another AdSession"):
        second.dot(x, y)
    with pytest.raises(ValueError, match="the variable belongs to another AdSession"):
        second.build_vector_problem(first.norm_sq_v(x))


def test_a_session_has_one_input() -> None:
    s = ro.AdSession()
    s.input_vector(3)
    with pytest.raises(ValueError, match=r"the session already has an input, of shape \(3,\)"):
        s.input_matrix(3, 2)


@pytest.mark.parametrize(
    "record",
    [lambda s: s.input_vector(0), lambda s: s.input_matrix(0, 2)],
    ids=["vector", "matrix"],
)
def test_an_empty_input_is_rejected(record: Callable[[ro.AdSession], object]) -> None:
    with pytest.raises(ValueError, match="the input must have at least one entry"):
        record(ro.AdSession())


def test_a_problem_needs_a_loss_that_depends_on_the_input() -> None:
    s = ro.AdSession()
    constant = s.constant_scalar(1.0)
    with pytest.raises(ValueError, match="no input"):
        s.build_vector_problem(constant)
    s.input_vector(3)
    with pytest.raises(ValueError, match="does not depend on the input"):
        s.build_vector_problem(constant)


def test_vector_and_matrix_problems_are_built_by_their_own_method() -> None:
    vector, matrix = ro.AdSession(), ro.AdSession()
    vector_loss = vector.norm_sq_v(vector.input_vector(3))
    matrix_loss = matrix.trace_m(matrix.input_matrix(2, 2))
    with pytest.raises(ValueError, match=r"the input has shape \(3,\): use build_vector_problem"):
        vector.build_matrix_problem(vector_loss)
    with pytest.raises(ValueError, match=r"the input has shape \(2, 2\): use build_matrix_problem"):
        matrix.build_vector_problem(matrix_loss)


def test_a_recorded_problem_runs_only_on_its_input_shape() -> None:
    s = ro.AdSession()
    problem = s.build_vector_problem(s.norm_sq_v(s.input_vector(3)))
    with pytest.raises(ValueError, match=r"is defined on points of shape \(3,\)"):
        ro.solve(ro.LBFGS(), problem, ro.Sphere(4), unit_columns(np.ones(4)), stop_after(0))
